"""LangGraph 흐름 구성 테스트: 노드 연결, 병렬 실행, 위원 결과의 순서. 외부 호출 없음."""
from __future__ import annotations

import asyncio

from app.core.pipeline import FaultAssessmentPipeline
from app.models.schemas import AccidentInput

DESC = "녹색 신호에 직진하는데 맞은편 차량이 좌회전하며 충돌했어요."


def test_graph_edges_follow_the_round_structure():
    edges = {(e.source, e.target) for e in FaultAssessmentPipeline().graph.get_graph().edges}
    assert {("prepare", "argue_a"), ("prepare", "argue_b")} <= edges          # 1라운드 병렬
    assert {("argue_a", "check_facts"), ("argue_b", "check_facts")} <= edges  # 둘 다 끝나야 사실검증
    assert {("check_facts", "rebut_a"), ("check_facts", "rebut_b")} <= edges
    assert ("clarify", "summarize") in edges and ("clarify", "__end__") in edges  # 질문이 있으면 설명을 건너뛴다


def test_parallel_stages_overlap_and_reviews_keep_reviewer_order():
    pipeline = FaultAssessmentPipeline()
    log: list[str] = []

    def wrap(agent, label, delay):
        original = agent.run

        async def run(context):
            log.append(f"start {label}")
            await asyncio.sleep(delay)
            result = await original(context)
            log.append(f"end {label}")
            return result

        agent.run = run

    wrap(pipeline.vehicle_a, "a", 0.02)
    wrap(pipeline.vehicle_b, "b", 0.02)
    for i, reviewer in enumerate(pipeline.reviewers):
        wrap(reviewer, f"r{i}", 0.03 * (3 - i))  # 첫 위원이 가장 늦게 끝나게 해도 결과 순서는 그대로여야 한다

    report = asyncio.run(pipeline.run(AccidentInput(description=DESC)))

    assert log.index("start b") < log.index("end a")                        # A/B 가 겹쳐 실행
    assert max(log.index(f"start r{i}") for i in range(3)) < min(log.index(f"end r{i}") for i in range(3))
    assert [r.perspective for r in report.reviews] == [r.perspective for r in pipeline.reviewers]
