export const partSize = 8 * 1024 * 1024;

export async function fingerprintFile(file: Blob, signal: AbortSignal): Promise<string> {
  if (!globalThis.crypto?.subtle) throw new Error('File verification requires HTTPS or localhost.');
  const parts = new Uint8Array(Math.ceil(file.size / partSize) * 32);
  for (let offset = 0; offset < file.size; offset += partSize) {
    signal.throwIfAborted();
    const digest = await crypto.subtle.digest('SHA-256', await file.slice(offset, offset + partSize).arrayBuffer());
    parts.set(new Uint8Array(digest), (offset / partSize) * 32);
  }
  signal.throwIfAborted();
  const hash = await crypto.subtle.digest('SHA-256', parts);
  return Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, '0')).join('');
}

export function assertResumeFile(job: { size_bytes: number; bytes_received: number; fingerprint?: string | null },
  size: number, fingerprint: string) {
  if (job.size_bytes !== size || (job.fingerprint && job.fingerprint !== fingerprint)) {
    throw new Error('Select the original file. Its contents must match this upload.');
  }
  if (job.bytes_received > 0 && !job.fingerprint) {
    throw new Error('This upload predates file verification. Add the original as a new upload.');
  }
}
