"""FaultAssessmentPipeline — 7개 에이전트의 라운드 흐름을 LangGraph StateGraph 로 진행시키는 오케스트레이션 로직.

흐름: 준비(범위 판별·후보 검색) → A/B 1차 논증(병렬) → 사실검증 → A/B 2차 반박(병렬) → 검토위원 3종(병렬)
      → 진행 에이전트 집계 → 질문 계획 → (질문이 없으면) 사용자용 설명

LangGraph 는 순서·병렬·분기만 맡는다. 모델 호출은 그대로 LLMClient 를 쓰고(LangChain 모델 객체를 쓰지 않는다),
검증 코드와 에이전트도 그래프 밖과 같다. 체크포인터는 붙이지 않았다 — 상태는 요청 한 번 동안 메모리에만 있다.
"""
from __future__ import annotations

import asyncio
import logging
import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.fact_checker import FactCheckerAgent
from app.agents.orchestrator import ProceedingAgent, plan_clarification
from app.agents.reviewer_precedent import ReviewerPrecedentAgent
from app.agents.reviewer_scene import ReviewerSceneAgent
from app.agents.reviewer_standard import ReviewerStandardAgent
from app.agents.vehicle_a import VehicleAAgent
from app.agents.vehicle_b import VehicleBAgent
from app.core.chart_lookup import find_candidate_charts, format_candidates
from app.core.llm_client import LLMClient
from app.core.reviewer_context import (
    cited_chart_numbers,
    format_cited_charts,
    format_precedents,
)
from app.core.scope_check import OutOfScopeError, check_scope
from app.core.user_summary import basis_for, reviewers_range, unconfirmed_facts, write_user_summary
from app.models.schemas import AccidentInput, AgentArgument, FaultReport

logger = logging.getLogger(__name__)

# 독립 평가가 이보다 적으면 편차·합의의 의미가 없어 심사를 중단한다
MIN_REVIEWS = 2


class PipelineState(TypedDict, total=False):
    """그래프가 노드 사이에 넘기는 상태. 병렬 노드는 서로 다른 키에 쓰고, 위원 결과만 합치는 규칙을 둔다."""

    accident: AccidentInput
    accident_text: str
    base_ctx: dict[str, Any]
    candidates: list[Any]
    warnings: list[str]
    arg_a1: AgentArgument
    arg_b1: AgentArgument
    fact_check: Any
    arg_a2: AgentArgument
    arg_b2: AgentArgument
    reviewer_context: dict[str, Any]
    reviewer_results: Annotated[dict[int, Any], operator.or_]  # 위원 번호 → ReviewScore 또는 Exception
    reviews: list[Any]
    report: FaultReport


class FaultAssessmentPipeline:
    def __init__(self) -> None:
        llm = LLMClient()  # 에이전트들이 LLMClient 인스턴스를 공유
        self.llm = llm  # 평가 도구가 파이프라인 1회 실행의 호출 수·토큰(llm.usage)을 읽는다
        self.vehicle_a = VehicleAAgent(llm)
        self.vehicle_b = VehicleBAgent(llm)
        self.fact_checker = FactCheckerAgent(llm)
        self.reviewers = [
            ReviewerStandardAgent(llm),
            ReviewerSceneAgent(llm),
            ReviewerPrecedentAgent(llm),
        ]
        self.proceeding = ProceedingAgent(llm)
        self.graph = self._build_graph()

    async def run(self, accident_input: AccidentInput) -> FaultReport:
        state = await self.graph.ainvoke({"accident": accident_input, "reviewer_results": {}})
        return state["report"]

    # ---------- 그래프 구성 ----------
    def _build_graph(self):
        g = StateGraph(PipelineState)
        g.add_node("prepare", self._prepare)
        g.add_node("argue_a", self._argue_a)
        g.add_node("argue_b", self._argue_b)
        g.add_node("check_facts", self._check_facts)
        g.add_node("rebut_a", self._rebut_a)
        g.add_node("rebut_b", self._rebut_b)
        g.add_node("review_context", self._review_context)
        reviewer_nodes = [r.name for r in self.reviewers]
        for i, name in enumerate(reviewer_nodes):
            g.add_node(name, self._reviewer_node(i))
        g.add_node("aggregate", self._aggregate)
        g.add_node("clarify", self._clarify)
        g.add_node("summarize", self._summarize)

        g.add_edge(START, "prepare")
        g.add_edge("prepare", "argue_a")
        g.add_edge("prepare", "argue_b")
        g.add_edge(["argue_a", "argue_b"], "check_facts")  # 둘 다 끝나야 진행
        g.add_edge("check_facts", "rebut_a")
        g.add_edge("check_facts", "rebut_b")
        g.add_edge(["rebut_a", "rebut_b"], "review_context")
        for name in reviewer_nodes:
            g.add_edge("review_context", name)
        g.add_edge(reviewer_nodes, "aggregate")
        g.add_edge("aggregate", "clarify")
        # 질문이 필요하면 설명은 답변 뒤에 쓰므로 바로 끝낸다
        g.add_conditional_edges("clarify", self._after_clarify, {"summarize": "summarize", END: END})
        g.add_edge("summarize", END)
        return g.compile()

    # ---------- 노드 ----------
    async def _prepare(self, state: PipelineState) -> dict[str, Any]:
        accident_input = state["accident"]
        # 지원 범위 밖(보행자/자전거/PM/단독사고)이면 LLM 호출 전에 중단한다. uncertain 은 경고만 남기고 진행.
        scope = check_scope(accident_input)
        if scope.status == "unsupported":
            raise OutOfScopeError(scope)
        # 사고 정황으로 후보 기준표를 한 번 조회해 논증/검증 에이전트에 공통 주입
        candidates = find_candidate_charts(accident_input)
        # 에이전트에는 파이썬 repr 이 아니라 읽기 쉬운 텍스트를 준다
        accident_text = accident_input.to_prompt_text()
        return {
            "accident_text": accident_text,
            "candidates": candidates,
            "base_ctx": {"accident_input": accident_text, "reference_charts": format_candidates(candidates)},
            "warnings": [scope.message] if scope.status == "uncertain" else [],
        }

    # 1라운드: A/B 병렬 1차 논증
    async def _argue_a(self, state: PipelineState) -> dict[str, Any]:
        return {"arg_a1": await self.vehicle_a.run({**state["base_ctx"], "round": 1, "opponent_argument": None})}

    async def _argue_b(self, state: PipelineState) -> dict[str, Any]:
        return {"arg_b1": await self.vehicle_b.run({**state["base_ctx"], "round": 1, "opponent_argument": None})}

    async def _check_facts(self, state: PipelineState) -> dict[str, Any]:
        fact_check = await self.fact_checker.run(
            {**state["base_ctx"], "argument_a": state["arg_a1"].content, "argument_b": state["arg_b1"].content}
        )
        return {"fact_check": fact_check}

    # 2라운드: 서로의 1차 주장을 받아 반박 (병렬)
    async def _rebut_a(self, state: PipelineState) -> dict[str, Any]:
        return {"arg_a2": await self.vehicle_a.run(
            {**state["base_ctx"], "round": 2, "opponent_argument": state["arg_b1"].content, "fact_check": state["fact_check"]}
        )}

    async def _rebut_b(self, state: PipelineState) -> dict[str, Any]:
        return {"arg_b2": await self.vehicle_b.run(
            {**state["base_ctx"], "round": 2, "opponent_argument": state["arg_a1"].content, "fact_check": state["fact_check"]}
        )}

    async def _review_context(self, state: PipelineState) -> dict[str, Any]:
        rounds = _rounds(state)
        # 위원에게는 A/B 가 실제로 인용한 (존재하는) 도표의 상세와, 판례 근거 등급을 함께 준다
        cited = cited_chart_numbers(rounds)
        return {"reviewer_context": {
            "accident_input": state["accident_text"],
            "rounds": rounds,
            "fact_check": state["fact_check"],
            "cited_charts": format_cited_charts(cited),
            "cited_chart_numbers": list(cited),
            # 질문 단계가 보기에 쓸 수 있는 도표: 인용된 도표 + 검색 후보 (후보의 상세 내용도 함께 준다)
            "candidate_chart_numbers": [m.chart_no for m in state["candidates"]],
            "reference_charts": state["base_ctx"]["reference_charts"],
            "precedents": format_precedents(cited),
        }}

    def _reviewer_node(self, index: int):
        async def review(state: PipelineState) -> dict[str, Any]:
            # 한 위원이 실패해도 그래프를 멈추지 않는다. CancelledError 등(Exception 이 아닌 것)은 삼키지 않는다
            try:
                result = await self.reviewers[index].run(state["reviewer_context"])
            except Exception as e:  # noqa: BLE001
                result = e
            return {"reviewer_results": {index: result}}

        return review

    async def _aggregate(self, state: PipelineState) -> dict[str, Any]:
        warnings = list(state["warnings"])
        reviews = []
        for i, reviewer in enumerate(self.reviewers):  # 완료 순서가 아니라 위원 순서로 모은다
            res = state["reviewer_results"][i]
            if isinstance(res, Exception):
                logger.error("검토위원 %s 평가 실패: %s", reviewer.name, res)
                warnings.append(f"검토위원 '{reviewer.perspective}' 평가에 실패해 제외했습니다 ({type(res).__name__}).")
            else:
                reviews.append(res)
        if len(reviews) < MIN_REVIEWS:
            raise RuntimeError(f"유효한 검토위원 평가가 {len(reviews)}건뿐이라 심사를 완료할 수 없습니다 (최소 {MIN_REVIEWS}건)")

        # 진행 에이전트가 취합해 최종 리포트 생성
        report = await self.proceeding.run(
            {"reviews": reviews, "rounds": state["reviewer_context"]["rounds"], "fact_check": state["fact_check"]}
        )
        if len(reviews) < len(self.reviewers):
            # 독립 평가가 줄어 신뢰도가 낮으므로 보수적으로 정밀 심사 대상으로 표시한다
            report.needs_precise_review = True
            report.flag_reasons.append(f"유효한 위원 평가가 {len(reviews)}건뿐임 (정상 {len(self.reviewers)}건)")
        # 위원의 숫자가 도표 기본 비율과 앞뒤가 안 맞으면(값/역할 오류 의심) 위원 3명이 일치해도 정밀 심사 대상으로 표시한다
        for rv in reviews:
            for w in rv.warnings:
                warnings.append(f"위원 '{rv.perspective}' 평가 의심: {w}")
        if any(rv.warnings for rv in reviews):
            report.needs_precise_review = True
            report.flag_reasons.append("위원 평가가 도표 기본 비율 등과 어긋남 (경고 참고)")
        return {"reviews": reviews, "report": report, "warnings": warnings}

    async def _clarify(self, state: PipelineState) -> dict[str, Any]:
        report, warnings = state["report"], list(state["warnings"])
        # 질문 단계: 정황에 없는 사실 때문에 결과가 크게 갈리면 사용자에게 물을 질문을 만든다 (실패해도 심사 결과는 유지)
        try:
            trace: list[str] = []
            questions, note, q_warnings = await plan_clarification(
                self.llm, {**state["reviewer_context"], "reviews": state["reviews"], "trace": trace}
            )
            report.clarification_trace = " | ".join(trace)
            report.clarifications = questions
            report.needs_clarification = bool(questions)
            report.clarification_note = note
            warnings += q_warnings
        except Exception as e:  # noqa: BLE001 - 보조 단계라 실패해도 본 결과를 막지 않는다
            logger.warning("질문 생성 실패: %s", e)
            warnings.append(f"질문 단계를 건너뛰었습니다 ({type(e).__name__}).")
        report.warnings = warnings
        return {"report": report, "warnings": warnings}

    @staticmethod
    def _after_clarify(state: PipelineState) -> str:
        return END if state["report"].needs_clarification else "summarize"

    async def _summarize(self, state: PipelineState) -> dict[str, Any]:
        # 사용자용 설명은 내부 정보(위원·사실검증)를 주지 않는 별도 호출로 쓴다.
        report = state["report"]
        low, high = reviewers_range(report)
        report.user_summary = await write_user_summary(
            self.llm, state["accident_text"], basis_for(report, None), low, high, unconfirmed=unconfirmed_facts(report)
        )
        return {"report": report}


def _rounds(state: PipelineState) -> list[AgentArgument]:
    return [state["arg_a1"], state["arg_b1"], state["arg_a2"], state["arg_b2"]]
