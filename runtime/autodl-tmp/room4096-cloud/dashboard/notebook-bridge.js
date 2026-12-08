/* Each widget route has one request textarea and one reply textarea. */
{
  const pending = new Map();

  async function dispatch(route, options) {
    const group = window.frameElement.closest(".room-dashboard");
    const request = group.querySelector(".room-request-" + route + " textarea");
    const response = group.querySelector(".room-response-" + route + " textarea");
    const id = crypto.randomUUID();
    const message = JSON.stringify({ id, body: JSON.parse(options.body || "{}") });
    if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
    Object.getOwnPropertyDescriptor(parent.HTMLTextAreaElement.prototype, "value").set.call(request, message);
    request.dispatchEvent(new parent.Event("input", { bubbles: true }));
    const deadline = Date.now() + 30000;
    while (Date.now() < deadline) {
      if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
      const reply = response.value && JSON.parse(response.value);
      if (reply && reply.id === id) return new Response(JSON.stringify(reply.data), { status: reply.status });
      await new Promise(resolve => setTimeout(resolve, 50));
    }
    throw new Error("训练内核响应超时");
  }

  window.fetch = async function (url, options = {}) {
    const match = /^\/api\/(status|stats|action|card-pool)$/.exec(String(url));
    if (!match) throw new Error("Unknown notebook dashboard endpoint");
    const route = match[1];
    const previous = pending.get(route) || Promise.resolve();
    const request = previous.catch(() => {}).then(() => dispatch(route, options));
    pending.set(route, request);
    try {
      return await request;
    } finally {
      if (pending.get(route) === request) pending.delete(route);
    }
  };
}
