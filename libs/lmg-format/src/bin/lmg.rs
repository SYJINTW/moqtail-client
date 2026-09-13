//! `lmg inspect <bundle>` -- print a Lean bundle's header and derived counts.
//! `lmg export <bundle> <out_dir>` -- write the bundle back out as a mesh.ply
//! plus a standard 3D Gaussian Splatting point_cloud.ply.

use lmg_format::{Bundle, Variant};
use std::path::Path;

fn inspect(bundle_path: &str) {
    let bundle = match Bundle::open(Path::new(bundle_path)) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    };
    let m = &bundle.meta;
    println!("format_version   {}", m.format_version);
    println!(
        "model_variant    {}",
        if m.variant == Variant::Hover { "hover" } else { "binding" }
    );
    println!("sh_degree        {}", m.sh_degree);
    println!("num_splats       {}", m.num_splats);
    println!("num_faces        {}", m.num_faces);
    println!("barycentric_mode {}", m.barycentric_mode);
    println!("scale_mode       {}", m.scale_mode);
    println!("mesh_file        {}", m.mesh_file);
    println!("mesh_sha256      {}", m.mesh_sha256);
    println!(
        "occupied_faces   {}",
        bundle.budgets.iter().filter(|b| **b > 0).count()
    );
    match bundle.derive() {
        Ok(d) => println!("derived          {} splats", d.xyz.len()),
        Err(e) => println!("derived          unavailable ({})", e),
    }
}

fn export(bundle_path: &str, out_dir: &str) {
    let bundle = match Bundle::open(Path::new(bundle_path)) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    };
    let derived = match bundle.derive() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    };

    let out_dir = Path::new(out_dir);
    if let Err(e) = std::fs::create_dir_all(out_dir) {
        eprintln!("error: {}: {}", out_dir.display(), e);
        std::process::exit(1);
    }

    let mesh_src = bundle.dir.join(&bundle.meta.mesh_file);
    let mesh_dst = out_dir.join(&bundle.meta.mesh_file);
    if let Err(e) = std::fs::copy(&mesh_src, &mesh_dst) {
        eprintln!("error: {} -> {}: {}", mesh_src.display(), mesh_dst.display(), e);
        std::process::exit(1);
    }

    let splats_dst = out_dir.join("point_cloud.ply");
    if let Err(e) = lmg_format::export_gaussian_ply(&bundle, &derived, &splats_dst) {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }

    println!("wrote {}", mesh_dst.display());
    println!("wrote {} ({} splats)", splats_dst.display(), derived.xyz.len());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("inspect") if args.len() == 3 => inspect(&args[2]),
        Some("export") if args.len() == 4 => export(&args[2], &args[3]),
        _ => {
            eprintln!("usage: lmg inspect <bundle.lmg>");
            eprintln!("       lmg export <bundle.lmg> <out_dir>");
            std::process::exit(2);
        }
    }
}
