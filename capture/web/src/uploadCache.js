// Keep the original locally until the server has accepted the last chunk.
export async function uploadCache(jobId, action, file) {
  const db = await new Promise((resolve, reject) => {
    const open = indexedDB.open("probesdf-uploads", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("files");
    open.onsuccess = () => resolve(open.result);
    open.onerror = () => reject(open.error);
  });
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(
        "files",
        action === "read" ? "readonly" : "readwrite",
      );
      const store = tx.objectStore("files");
      const request =
        action === "read"
          ? store.get(jobId)
          : action === "remove"
            ? store.delete(jobId)
            : store.put(file, jobId);
      tx.oncomplete = () => resolve(request.result);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}
