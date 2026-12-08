"""Serve the original Room dashboard through the authenticated Jupyter widget channel."""
import html
import json
from pathlib import Path

import ipywidgets as widgets

from dashboard import Dashboard, object_json


def show(root):
    root = Path(root).resolve()
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    candidates = (Path(__file__).resolve().parents[1] / "source", root.parent / "source")
    launchers = [base / "train_jc_room_auto.py" for base in candidates]
    launcher = next((path for path in launchers if path.is_file()), launchers[0])
    app = Dashboard(root, launcher=launcher, runtime=Path(state["config"]["runtime"]).resolve())
    endpoints = {"status": lambda body: (200, app.status()),
                 "stats": lambda body: (200, app.poll_stats()),
                 "card-pool": lambda body: app.card_pool_response(),
                 "action": app.action}
    channels = []
    for name, handler in endpoints.items():
        request = widgets.Textarea(continuous_update=True, layout=widgets.Layout(display="none"))
        response = widgets.Textarea(layout=widgets.Layout(display="none"))
        request.add_class("room-request-" + name)
        response.add_class("room-response-" + name)

        def dispatch(change, handler=handler, response=response):
            request_id = None
            try:
                message = object_json(change["new"])
                request_id = message.get("id")
                body = message.get("body", {})
                if not isinstance(request_id, str) or not request_id or not isinstance(body, dict):
                    raise ValueError("Expected a request id and a JSON object body")
            except (ValueError, TypeError, RecursionError) as exc:
                status, data = 400, {"error": str(exc)}
            else:
                try:
                    status, data = handler(body)
                except (ValueError, KeyError, OSError, TypeError, RecursionError) as exc:
                    status, data = 500, {"error": str(exc)}
            response.value = json.dumps(dict(id=request_id, status=status, data=data), ensure_ascii=False)

        request.observe(dispatch, names="value")
        channels.extend((request, response))
    assets = Path(__file__).resolve().parent
    page = (assets / "index.html").read_text(encoding="utf-8")
    style = (assets / "style.css").read_text(encoding="utf-8")
    script = (assets / "app.js").read_text(encoding="utf-8")
    bridge = (assets / "notebook-bridge.js").read_text(encoding="utf-8")
    page = page.replace('<link rel="stylesheet" href="/style.css">', '<style>' + style + '</style>')
    page = page.replace('<script src="/app.js" defer></script>', '')
    page = page.replace('__TRAINING_TOKEN__', app.token)
    page = page.replace('</body>', '<script>' + bridge + '\n' + script + '</script></body>')
    frame = widgets.HTML(value='<iframe title="Room 训练看板" style="width:100%;height:88vh;border:0" srcdoc="'
                         + html.escape(page, quote=True) + '"></iframe>', layout=widgets.Layout(width="100%"))
    group = widgets.VBox([*channels, frame], layout=widgets.Layout(width="100%"))
    group.add_class("room-dashboard")
    return group

