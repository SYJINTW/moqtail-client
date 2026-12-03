// GSMOQ_DATA: dataset folder served at /data/ (catalog.json, tile_model_online<suffix>.json; its model_txt at /data/model<suffix>.txt,
// suffix '' | _extent | _<exported model's name>); GSMOQ_TRACE: camera paths (comma list) served at /trace.json and /trace<k>.json; GSMOQ_RELAY: the relay's URL and
// certificate hash as JSON, served at /relay.json (the page's defaults: the bare page URL then works, no hash to copy);
// GSMOQ_RECORD_DIR: where a viewer's recorded camera path is kept (PUT /record/<name>, the page's record=).
import { defineConfig } from 'vite'
import { createReadStream, createWriteStream, existsSync, mkdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

export default defineConfig({
  build: { target: 'esnext' },
  plugins: [
    {
      name: 'gsmoq-data',
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          const url = decodeURIComponent((req.url ?? '').split('?')[0])
          const data = process.env.GSMOQ_DATA
          const record = /^\/record\/([\w-]{1,64})$/.exec(url)
          if (req.method === 'PUT' && record && process.env.GSMOQ_RECORD_DIR) {
            mkdirSync(process.env.GSMOQ_RECORD_DIR, { recursive: true })
            req.pipe(createWriteStream(join(process.env.GSMOQ_RECORD_DIR, `${record[1]}.json`))).on('finish', () => res.end())
            return
          }
          let file: string | undefined
          if (url === '/relay.json') {
            res.statusCode = process.env.GSMOQ_RELAY ? 200 : 404
            return res.end(process.env.GSMOQ_RELAY)
          }
          // /trace.json the first camera path of GSMOQ_TRACE (a comma list), /trace<k>.json its k-th, round and round
          const paths = (process.env.GSMOQ_TRACE ?? '').split(',')
          if (/^\/trace\d*\.json$/.test(url)) file = paths[Number(url.slice(6, -5)) % paths.length]
          // the tile quality model's trees: model.txt in the dataset folder (a copied dataset), else where its spec says
          // (model<suffix>.txt: the one tile_model_online<suffix>.json names)
          else if (/^\/data\/model(_\w+)?\.txt$/.test(url) && data) {
            const suffix = url.slice('/data/model'.length, -'.txt'.length)
            const spec = join(data, `tile_model_online${suffix}.json`)
            file = existsSync(join(data, `model${suffix}.txt`)) ? join(data, `model${suffix}.txt`) : existsSync(spec) ? JSON.parse(readFileSync(spec, 'utf8')).model_txt : undefined
          }
          else if (url.startsWith('/data/') && data) file = join(data, url.slice(6))
          else return next()
          if (!file || url.includes('..') || !existsSync(file)) {
            res.statusCode = 404 // never the page itself in place of a missing data file
            return res.end()
          }
          createReadStream(file).pipe(res)
        })
      },
    },
  ],
})
