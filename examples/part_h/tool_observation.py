"""让工具调用保留调用编号，并区分已读空表与未能读取。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    call_id: str
    table: str


@dataclass(frozen=True)
class Observation:
    call_id: str
    table: str
    status: str
    rows: tuple[tuple[str, int], ...] = ()


def execute(request: Request, tables: dict[str, tuple[tuple[str, int], ...]]) -> Observation:
    # 这里模拟的是本地、只读的月报工具；工具名在进入执行器前已经确定。
    if request.table not in {"交易明细", "退款明细"}:
        return Observation(request.call_id, request.table, "不支持的表")
    if request.table not in tables:
        return Observation(request.call_id, request.table, "不可用")
    return Observation(request.call_id, request.table, "已读取", tables[request.table])


def keep_call(no_call_loss: float, call_only_loss: float, result_loss: float, threshold: float) -> bool:
    # Toolformer 的两种对照分别拿掉整个调用、只拿掉返回值。
    # 教学示例直接传入加权后缀损失。
    reference_loss = min(no_call_loss, call_only_loss)
    return reference_loss - result_loss >= threshold


def main() -> None:
    refund = Request("call-1", "退款明细")
    absent = execute(refund, {})
    empty = execute(refund, {"退款明细": ()})
    present = execute(refund, {"退款明细": (("R01", 1000),)})

    assert (absent.status, empty.status, present.status) == ("不可用", "已读取", "已读取")
    assert absent.rows == empty.rows == () and present.rows == (("R01", 1000),)
    assert all(obs.call_id == refund.call_id for obs in (absent, empty, present))
    print(absent, empty, present, sep="\n")
    assert keep_call(2.4, 1.8, 0.9, threshold=0.5)
    assert not keep_call(2.4, 1.8, 1.6, threshold=0.5)
    print("有用的调用通过筛选。只带来轻微改善的调用被丢弃。")


if __name__ == "__main__":
    main()
