"""在三份固定版本的任务文件上复查 11.4 的计数。只读配置，不执行外部源码。"""

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


# 在浏览器中保存这三个文件，放入同一个目录。运行时不需要联网或模型密钥。
FILES = {
    "tasks_test.py": (
        "https://raw.githubusercontent.com/sierra-research/tau-bench/"
        "59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/airline/tasks_test.py",
        "14cdb6b4fe810faac9a0cc8395d3c7b32c883a979d1cde8c8003ae25a93d2ff3",
    ),
    "test.raw.json": (
        "https://raw.githubusercontent.com/web-arena-x/webarena/"
        "dce04686a56253aefba7b18a4fa0937cf1dc987b/config_files/test.raw.json",
        "7b50386fd69163dbc05d615d834df4c6ed2c35596e97a1b10d17451c02537652",
    ),
    "webarena-verified.json": (
        "https://raw.githubusercontent.com/ServiceNow/webarena-verified/"
        "6473f72db5dcefc97b5725b59e734504edc28a21/assets/dataset/webarena-verified.json",
        "d65275660814663375028e9017e1f929e3c38321041b125795e2713b52243d30",
    ),
}


def read_snapshot(folder: Path, name: str) -> str:
    url, expected = FILES[name]
    path = folder / name
    data = path.read_bytes() if path.is_file() else b""
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"缺文件或文件版本不同。请把 {url} 保存到 {path}")
    return data.decode("utf-8")


def airline(source: str) -> None:
    # 仅解析 TASKS 的语法树。按旧版环境实现，两个查询只读，转人工不参加重放。
    tree = ast.parse(source)
    (tasks,) = [
        stmt.value.elts
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "TASKS"
    ]
    groups = Counter()
    read_only = {"get_user_details", "get_reservation_details"}
    handoff = "transfer_to_human_agents"
    for task in tasks:
        args = {kw.arg: kw.value for kw in task.keywords}
        if ast.literal_eval(args["outputs"]):
            continue
        names = {
            ast.literal_eval(kw.value)
            for action in args["actions"].elts
            for kw in action.keywords if kw.arg == "name"
        }
        if names <= read_only | {handoff}:
            if handoff in names:
                groups["含转人工"] += 1
            elif names:
                groups["只查询"] += 1
            else:
                groups["无动作"] += 1
    assert len(tasks) == 50 and groups == {"无动作": 7, "只查询": 8, "含转人工": 4}
    print(f"旧版航空｜无需输出且参考动作不写库 {sum(groups.values())}/{len(tasks)}", dict(groups))


def web(old: list[dict], revised: list[dict]) -> None:
    # 同一题可能配多个检查。按任务编号计数，不能把检查条数当题数。
    before = {row["task_id"]: row["eval"] for row in old}
    after = {row["task_id"]: row["eval"] for row in revised}
    assert len(before) == len(old) == len(revised) == 812 and before.keys() == after.keys()
    old_types = Counter(tuple(config["eval_types"]) for config in before.values())
    with_event = sum(
        any(check["evaluator"] == "NetworkEventEvaluator" for check in checks)
        for checks in after.values()
    )
    assert old_types == {
        ("string_match",): 325,
        ("url_match",): 66,
        ("program_html",): 282,
        ("string_match", "url_match"): 10,
        ("url_match", "program_html"): 129,
    }
    assert with_event == 488
    print("WebArena｜原版任务的判分器组合", dict(old_types))
    print(f"WebArena-Verified｜至少检查一次网络事件 {with_event}/{len(after)}")

    months = before[108]["reference_answers"]["fuzzy_match"]
    counts = [int(re.search(r": (\d+) orders", item)[1]) for item in months]
    rows = after[108][0]["expected"]["retrieved_data"]
    assert counts == [r["count"] for r in rows] == [12, 7, 5, 9, 5]
    status = before[474]["program_html"][0]["required_contents"]["exact_match"]
    event = after[474][1]["expected"]
    assert status == "Canceled" and event["url"].endswith("/cancel/order_id/305/")
    assert event["http_method"] == "POST" and event["response_status"] == 302
    print("第 108 题｜各月订单数", counts)
    print("第 474 题｜原版页面状态", status, "修订版核对的事件", event)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", help="三个原始任务文件所在目录。省略时列出下载地址。")
    folder = parser.parse_args().folder
    if folder is None:
        for name, (url, _) in FILES.items():
            print(name, url)
        return
    airline(read_snapshot(folder, "tasks_test.py"))
    web(
        json.loads(read_snapshot(folder, "test.raw.json")),
        json.loads(read_snapshot(folder, "webarena-verified.json")),
    )


if __name__ == "__main__":
    main()
