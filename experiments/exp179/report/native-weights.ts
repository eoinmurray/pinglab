/** Read retained native float arrays; saved initializers need not describe transferred matrices. */
import { inflateRawSync } from 'node:zlib';

export function weightStatistics(bytes: Uint8Array, key: string) {
  const data = Buffer.from(bytes);
  let end = data.length - 22;
  while (end >= Math.max(0, data.length - 65557) && data.readUInt32LE(end) !== 0x06054b50) end--;
  if (end < Math.max(0, data.length - 65557)) throw new Error('Invalid native NPZ directory');
  let pos = data.readUInt32LE(end + 16);
  const count = data.readUInt16LE(end + 10);
  let npy: Buffer | undefined;
  for (let i = 0; i < count; i++) {
    if (data.readUInt32LE(pos) !== 0x02014b50) throw new Error('Invalid NPZ entry');
    const compression = data.readUInt16LE(pos + 10), size = data.readUInt32LE(pos + 20);
    const nameSize = data.readUInt16LE(pos + 28), extra = data.readUInt16LE(pos + 30), comment = data.readUInt16LE(pos + 32);
    const name = data.toString('utf8', pos + 46, pos + 46 + nameSize);
    if (name === `${key}.npy`) {
      const local = data.readUInt32LE(pos + 42);
      if (data.readUInt32LE(local) !== 0x04034b50) throw new Error('Invalid NPZ local entry');
      const start = local + 30 + data.readUInt16LE(local + 26) + data.readUInt16LE(local + 28);
      const payload = data.subarray(start, start + size);
      npy = compression === 0 ? payload : compression === 8 ? inflateRawSync(payload) : undefined;
      if (!npy) throw new Error('Unsupported native NPZ compression');
      break;
    }
    pos += 46 + nameSize + extra + comment;
  }
  if (!npy || npy.toString('latin1', 0, 6) !== '\x93NUMPY') throw new Error('Missing native parameter array');
  const major = npy[6], start = major === 1 ? 10 : 12;
  const length = major === 1 ? npy.readUInt16LE(8) : npy.readUInt32LE(8);
  const header = npy.toString('latin1', start, start + length);
  const dtype = header.match(/['"]descr['"]\s*:\s*['"]([^'"]+)['"]/)?.[1];
  const stride = dtype === '<f4' ? 4 : dtype === '<f8' ? 8 : undefined;
  if (!stride) throw new Error(`Unsupported native weight dtype ${dtype}`);
  const body = npy.subarray(start + length);
  let nonzero = 0, mean = 0, variance = 0, total = body.length / stride;
  for (let offset = 0; offset < body.length; offset += stride) {
    const value = stride === 4 ? body.readFloatLE(offset) : body.readDoubleLE(offset);
    if (!Number.isFinite(value)) throw new Error('Nonfinite retained weight');
    if (value !== 0) {
      nonzero++; const delta = value - mean; mean += delta / nonzero; variance += delta * (value - mean);
    }
  }
  return { total, nonzero, mean, sd: nonzero ? Math.sqrt(variance / nonzero) : 0 };
}
