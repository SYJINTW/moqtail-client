// GSMOQ_DATA: dataset folder served at /data/ (catalog.json, tile_model_online.json; its model_txt at /data/model.txt); GSMOQ_TRACE: camera path served at /trace.json.
import { defineConfig } from 'vite'
import { createReadStream, existsSync, readFileSync } from 'node:fs'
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
          let file: string | undefined
          if (url === '/trace.json') file = process.env.GSMOQ_TRACE
          // the tile quality model's trees: model.txt in the dataset folder (a copied dataset), else where its spec says
          else if (url === '/data/model.txt' && data)
            file = existsSync(join(data, 'model.txt')) ? join(data, 'model.txt') : JSON.parse(readFileSync(join(data, 'tile_model_online.json'), 'utf8')).model_txt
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
