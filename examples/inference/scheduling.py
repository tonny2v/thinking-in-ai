"""比较固定批次和逐轮补位的教学调度器，各步等时且每步生成一个 token。"""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    name: str
    ready: int
    steps: int


def schedule(requests: tuple[Request, ...], *, refill: bool):
    waiting = deque(requests)
    active: dict[str, int] = {}
    timeline = []
    while waiting or active:
        tick = len(timeline) + 1
        # 两个槽位。固定批次在全部结束后开新一批，逐轮补位可并入后续请求。
        if refill or not active:
            while waiting and waiting[0].ready <= tick and len(active) < 2:
                request = waiting.popleft()
                active[request.name] = request.steps
        timeline.append(tuple(active))
        active = {name: remaining - 1 for name, remaining in active.items() if remaining > 1}
    return timeline


def main() -> None:
    requests = (Request("A", 1, 3), Request("B", 2, 1), Request("C", 3, 2))
    fixed = schedule(requests, refill=False)
    continuous = schedule(requests, refill=True)
    assert fixed == [("A",), ("A",), ("A",), ("B", "C"), ("C",)]
    assert continuous == [("A",), ("A", "B"), ("A", "C"), ("C",)]
    assert sum(map(len, fixed)) == sum(map(len, continuous)) == 6
    print("固定批次：", fixed, "逐步补位：", continuous)


if __name__ == "__main__":
    main()
