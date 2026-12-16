// Service worker: receives pushes from the Mac and shows them as notifications.
// Every push also carries the latest hold status, which is stored so the app
// page can show it when opened.

const STATUS_CACHE = "hold-status";
const STATUS_URL = "./status.json";

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("push", (event) => {
  let message = {};
  try {
    message = event.data ? event.data.json() : {};
  } catch (e) {
    message = { title: "ממתין", body: event.data ? event.data.text() : "" };
  }

  const title = message.title || "ממתין";
  const options = {
    body: message.body || "",
    tag: message.kind === "alert" ? "alert" : "update",   // updates replace each other
    renotify: true,
    icon: "icon-192.png",
    badge: "icon-192.png",
    data: { kind: message.kind || "update" },
  };

  const save = message.status
    ? caches.open(STATUS_CACHE).then((cache) =>
        cache.put(
          STATUS_URL,
          new Response(JSON.stringify({ ...message.status, receivedAt: Date.now() }), {
            headers: { "Content-Type": "application/json" },
          })
        )
      )
    : Promise.resolve();

  event.waitUntil(
    Promise.all([
      save,
      self.registration.showNotification(title, options),
      self.clients.matchAll({ type: "window" }).then((clients) =>
        clients.forEach((client) => client.postMessage({ type: "status" }))
      ),
    ])
  );
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  event.waitUntil(
    self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((clients) => {
      for (const client of clients) {
        if ("focus" in client) return client.focus();
      }
      return self.clients.openWindow("./");
    })
  );
});
