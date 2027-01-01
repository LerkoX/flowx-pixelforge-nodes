#!/usr/bin/env python3
"""生成纯编排节点的 flowx.json + ui/widget-def.js（main.py 需手写校验逻辑）。

用法：python3 _tools/gen-orch-nodes.py <spec.json>
spec: [{"dir": "nodes/sd/tela-prompt", "name": ..., "displayName": ..., "description": ...,
        "icon": ..., "tags": [...], "params": [{name,type,default,description,widget}],
        "outputs": [{name,type,description}], "note": "..."}]
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build(spec):
    d = os.path.join(ROOT, spec["dir"])
    os.makedirs(os.path.join(d, "ui"), exist_ok=True)
    params = []
    env = {}
    for p in spec["params"]:
        item = {"name": p["name"], "type": p.get("type", "string"),
                "required": bool(p.get("required", False)),
                "description": p["description"]}
        if not p.get("required"):
            item["default"] = p.get("default", "")
        params.append(item)
        env[p["name"].upper()] = "{{ Param.%s }}" % p["name"]
    doc = {
        "name": spec["name"],
        "displayName": spec["displayName"],
        "description": spec["description"],
        "version": spec.get("version", "1.0.0"),
        "author": "LerkoX",
        "tags": spec.get("tags", ["video", "tela", "config"]),
        "icon": spec.get("icon", "🎛️"),
        "language": "python",
        "entry": "main.py",
        "files": spec.get("files", ["flowx_client.py"]),
        "parameters": params,
        "env": env,
        "outputs": spec["outputs"],
        "extract": {"type": "codec-block"},
        "ui": {"entry": "ui/node-widget.js",
               "width": spec.get("width", 320), "height": spec.get("height", -1),
               "collapsed": False, "apiVersion": 1},
        "timeout": spec.get("timeout", 60),
        "executor": {"supportedTypes": ["local"], "preferredType": "local"},
    }
    with open(os.path.join(d, "flowx.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")

    fields = []
    for p in spec["params"]:
        w = p.get("widget") or {"kind": "text"}
        fld = {"key": p["name"], "label": p.get("label", p["name"])}
        fld.update(w)
        fields.append(fld)
    lines = ["const WIDGET_SPEC = {",
             "  icon: '%s'," % spec.get("icon", "🎛️"),
             "  title: '%s'," % spec["displayName"],
             "  fields: ["]
    for fld in fields:
        lines.append("    %s," % json.dumps(fld, ensure_ascii=False))
    lines.append("  ],")
    if spec.get("note"):
        lines.append("  note: %s," % json.dumps(spec["note"], ensure_ascii=False))
    lines.append("}")
    with open(os.path.join(d, "ui", "widget-def.js"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return d


def main():
    spec_path = sys.argv[1]
    specs = json.load(open(spec_path, encoding="utf-8"))
    for s in specs:
        d = build(s)
        print("generated", os.path.relpath(d, ROOT))


if __name__ == "__main__":
    main()
