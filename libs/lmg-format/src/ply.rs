//! Minimal binary-little-endian PLY mesh reader.
//!
//! ponytail: hand-rolled instead of pulling in a PLY crate. The only PLY this
//! crate ever reads is the mesh emitted by trimesh: binary_little_endian, a
//! `vertex` element with float x/y/z (plus colour properties we skip) and a
//! `face` element with one `list uchar int` property. Ceiling: ascii PLY and
//! big-endian are rejected, not parsed. Swap in a real PLY crate if the mesh
//! source ever changes.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub struct Mesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
}

/// A standard 3D Gaussian Splatting point cloud, laid out exactly the way
/// `GaussianModel.save_ply` in `scene/gaussian_model.py` writes it: binary
/// little-endian, `x y z nx ny nz f_dc_* f_rest_* opacity scale_* rot_*`, all
/// `f4`, values un-activated (log-space scale, logit opacity) same as the
/// arrays a Lean bundle stores.
pub struct GaussianPly<'a> {
    pub xyz: &'a [[f32; 3]],
    /// Flat, channel-major: `n` rows of 3.
    pub f_dc: &'a [f32],
    /// Flat, channel-major: `n` rows of `f_rest.len() / n`.
    pub f_rest: &'a [f32],
    pub opacity: &'a [f32],
    pub scaling: &'a [[f32; 3]],
    pub rotation: &'a [[f32; 4]],
}

/// Write a `GaussianPly`. Property order matches `construct_list_of_attributes`
/// so any standard 3DGS viewer or `GaussianModel.load_ply` reads it back.
pub fn write_gaussian_ply(path: &Path, g: &GaussianPly) -> Result<(), String> {
    let n = g.xyz.len();
    let n_rest = if n == 0 { 0 } else { g.f_rest.len() / n };
    if g.f_dc.len() != n * 3 {
        return Err(format!("f_dc has {} values, expected {}", g.f_dc.len(), n * 3));
    }
    if g.f_rest.len() != n * n_rest {
        return Err("f_rest is not evenly divisible by splat count".into());
    }
    if g.opacity.len() != n || g.scaling.len() != n || g.rotation.len() != n {
        return Err("xyz/opacity/scaling/rotation length mismatch".into());
    }

    let mut header = String::new();
    header.push_str("ply\nformat binary_little_endian 1.0\n");
    header.push_str(&format!("element vertex {}\n", n));
    for p in ["x", "y", "z", "nx", "ny", "nz"] {
        header.push_str(&format!("property float {}\n", p));
    }
    for i in 0..3 {
        header.push_str(&format!("property float f_dc_{}\n", i));
    }
    for i in 0..n_rest {
        header.push_str(&format!("property float f_rest_{}\n", i));
    }
    header.push_str("property float opacity\n");
    for i in 0..3 {
        header.push_str(&format!("property float scale_{}\n", i));
    }
    for i in 0..4 {
        header.push_str(&format!("property float rot_{}\n", i));
    }
    header.push_str("end_header\n");

    let f = File::create(path).map_err(|e| format!("{}: {}", path.display(), e))?;
    let mut w = BufWriter::new(f);
    w.write_all(header.as_bytes()).map_err(|e| e.to_string())?;

    let put = |w: &mut BufWriter<File>, v: f32| w.write_all(&v.to_le_bytes());
    for i in 0..n {
        put(&mut w, g.xyz[i][0]).map_err(|e| e.to_string())?;
        put(&mut w, g.xyz[i][1]).map_err(|e| e.to_string())?;
        put(&mut w, g.xyz[i][2]).map_err(|e| e.to_string())?;
        put(&mut w, 0.0).map_err(|e| e.to_string())?;
        put(&mut w, 0.0).map_err(|e| e.to_string())?;
        put(&mut w, 0.0).map_err(|e| e.to_string())?;
        for c in 0..3 {
            put(&mut w, g.f_dc[i * 3 + c]).map_err(|e| e.to_string())?;
        }
        for c in 0..n_rest {
            put(&mut w, g.f_rest[i * n_rest + c]).map_err(|e| e.to_string())?;
        }
        put(&mut w, g.opacity[i]).map_err(|e| e.to_string())?;
        for c in 0..3 {
            put(&mut w, g.scaling[i][c]).map_err(|e| e.to_string())?;
        }
        for c in 0..4 {
            put(&mut w, g.rotation[i][c]).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn scalar_size(ty: &str) -> Option<usize> {
    Some(match ty {
        "char" | "uchar" | "int8" | "uint8" => 1,
        "short" | "ushort" | "int16" | "uint16" => 2,
        "int" | "uint" | "int32" | "uint32" | "float" | "float32" => 4,
        "double" | "float64" | "int64" | "uint64" => 8,
        _ => return None,
    })
}

enum Prop {
    Scalar { name: String, ty: String },
    List { count_ty: String, item_ty: String },
}

struct Element {
    name: String,
    count: usize,
    props: Vec<Prop>,
}

fn read_u32(buf: &[u8], off: usize, ty: &str) -> u32 {
    match ty {
        "uchar" | "uint8" | "char" | "int8" => buf[off] as u32,
        "short" | "ushort" | "int16" | "uint16" => {
            u16::from_le_bytes([buf[off], buf[off + 1]]) as u32
        }
        _ => u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]),
    }
}

/// Parses a mesh from memory, no disk access.
pub fn parse_mesh_bytes(raw: &[u8]) -> Result<Mesh, String> {
    let marker = b"end_header\n";
    let hdr_end = raw
        .windows(marker.len())
        .position(|w| w == marker)
        .ok_or("no end_header")?
        + marker.len();
    let header = std::str::from_utf8(&raw[..hdr_end]).map_err(|e| e.to_string())?;

    if !header.contains("format binary_little_endian") {
        return Err("only binary_little_endian PLY is supported".into());
    }

    let mut elements: Vec<Element> = Vec::new();
    for line in header.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f.as_slice() {
            ["element", name, count] => elements.push(Element {
                name: (*name).to_string(),
                count: count.parse().map_err(|_| "bad element count")?,
                props: Vec::new(),
            }),
            ["property", "list", count_ty, item_ty, _] => {
                let e = elements.last_mut().ok_or("property before element")?;
                e.props.push(Prop::List {
                    count_ty: (*count_ty).to_string(),
                    item_ty: (*item_ty).to_string(),
                });
            }
            ["property", ty, name] => {
                let e = elements.last_mut().ok_or("property before element")?;
                e.props.push(Prop::Scalar {
                    name: (*name).to_string(),
                    ty: (*ty).to_string(),
                });
            }
            _ => {}
        }
    }

    let body = &raw[hdr_end..];
    let mut off = 0usize;
    let mut vertices = Vec::new();
    let mut faces = Vec::new();

    for el in &elements {
        let is_vertex = el.name == "vertex";
        let is_face = el.name == "face";

        for _ in 0..el.count {
            let mut xyz = [0f32; 3];
            for prop in &el.props {
                match prop {
                    Prop::Scalar { name, ty } => {
                        let sz = scalar_size(ty).ok_or_else(|| format!("unknown type {}", ty))?;
                        if off + sz > body.len() {
                            return Err("truncated PLY body".into());
                        }
                        if is_vertex {
                            let slot = match name.as_str() {
                                "x" => Some(0),
                                "y" => Some(1),
                                "z" => Some(2),
                                _ => None,
                            };
                            if let Some(i) = slot {
                                if sz != 4 {
                                    return Err("vertex coords must be float32".into());
                                }
                                xyz[i] = f32::from_le_bytes([
                                    body[off], body[off + 1], body[off + 2], body[off + 3],
                                ]);
                            }
                        }
                        off += sz;
                    }
                    Prop::List { count_ty, item_ty } => {
                        let csz = scalar_size(count_ty).ok_or("bad list count type")?;
                        if off + csz > body.len() {
                            return Err("truncated PLY body".into());
                        }
                        let n = read_u32(body, off, count_ty) as usize;
                        off += csz;
                        let isz = scalar_size(item_ty).ok_or("bad list item type")?;
                        if off + isz * n > body.len() {
                            return Err("truncated PLY body".into());
                        }
                        if is_face {
                            if n != 3 {
                                return Err("mesh must be triangulated".into());
                            }
                            faces.push([
                                read_u32(body, off, item_ty),
                                read_u32(body, off + isz, item_ty),
                                read_u32(body, off + 2 * isz, item_ty),
                            ]);
                        }
                        off += isz * n;
                    }
                }
            }
            if is_vertex {
                vertices.push(xyz);
            }
        }
    }

    let nv = vertices.len() as u32;
    if let Some(bad) = faces.iter().flatten().find(|i| **i >= nv) {
        return Err(format!(
            "face references vertex {} but the mesh has {} vertices",
            bad, nv
        ));
    }

    Ok(Mesh { vertices, faces })
}

/// Reads and parses a mesh from a file, via parse_mesh_bytes.
pub fn read_mesh(path: &Path) -> Result<Mesh, String> {
    let mut reader = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    parse_mesh_bytes(&raw)
}
/// Read every scalar-float `vertex` property of a binary_little_endian PLY,
/// by name. Used to check `write_gaussian_ply` output against a reference
/// point cloud in tests; not meant for general PLY ingestion (list
/// properties on the vertex element are rejected, matching `read_mesh`'s
/// ceiling).
pub fn read_named_vertex_f32(path: &Path) -> Result<std::collections::HashMap<String, Vec<f32>>, String> {
    let mut reader = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).map_err(|e| e.to_string())?;

    let marker = b"end_header\n";
    let hdr_end = raw
        .windows(marker.len())
        .position(|w| w == marker)
        .ok_or("no end_header")?
        + marker.len();
    let header = std::str::from_utf8(&raw[..hdr_end]).map_err(|e| e.to_string())?;
    if !header.contains("format binary_little_endian") {
        return Err("only binary_little_endian PLY is supported".into());
    }

    let mut elements: Vec<Element> = Vec::new();
    for line in header.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f.as_slice() {
            ["element", name, count] => elements.push(Element {
                name: (*name).to_string(),
                count: count.parse().map_err(|_| "bad element count")?,
                props: Vec::new(),
            }),
            ["property", "list", count_ty, item_ty, _] => {
                let e = elements.last_mut().ok_or("property before element")?;
                e.props.push(Prop::List {
                    count_ty: (*count_ty).to_string(),
                    item_ty: (*item_ty).to_string(),
                });
            }
            ["property", ty, name] => {
                let e = elements.last_mut().ok_or("property before element")?;
                e.props.push(Prop::Scalar {
                    name: (*name).to_string(),
                    ty: (*ty).to_string(),
                });
            }
            _ => {}
        }
    }

    let body = &raw[hdr_end..];
    let mut off = 0usize;
    let mut out: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();

    for el in &elements {
        let is_vertex = el.name == "vertex";
        if is_vertex {
            for p in &el.props {
                if let Prop::Scalar { name, .. } = p {
                    out.entry(name.clone()).or_insert_with(|| Vec::with_capacity(el.count));
                }
            }
        }
        for _ in 0..el.count {
            for prop in &el.props {
                match prop {
                    Prop::Scalar { name, ty } => {
                        let sz = scalar_size(ty).ok_or_else(|| format!("unknown type {}", ty))?;
                        if off + sz > body.len() {
                            return Err("truncated PLY body".into());
                        }
                        if is_vertex {
                            if ty != "float" && ty != "float32" {
                                return Err(format!("{} is not float32", name));
                            }
                            let v = f32::from_le_bytes([
                                body[off],
                                body[off + 1],
                                body[off + 2],
                                body[off + 3],
                            ]);
                            out.get_mut(name).unwrap().push(v);
                        }
                        off += sz;
                    }
                    Prop::List { .. } => {
                        return Err(format!("{} has a list property", el.name));
                    }
                }
            }
        }
    }
    Ok(out)
}
