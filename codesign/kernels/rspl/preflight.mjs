import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const source = process.argv[2];
const { transpileSource } = await import(pathToFileURL(resolve('src/lib/transpiler.js')));
const { asm } = await transpileSource(readFileSync(source, 'utf8'), {
  optimize: false,
  reorder: false,
  debugInfo: true,
  rspqWrapper: false,
  defines: {},
  patchFunctions: [],
  fileLoader: (name) => readFileSync(resolve(dirname(source), name), 'utf8'),
});
process.stdout.write(asm);
