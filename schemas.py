"""
schemas.py
==========
Single source of truth for all shared Pydantic models.

Every other module in the project imports from here.
No duplicate schema definitions should exist elsewhere.

Design notes
------------
* ``extra="forbid"`` is intentionally used so that unexpected fields
  from an LLM are caught as validation errors and corrected via the
  retry loop, rather than silently accepted. The prompts are written
  to match these schemas exactly.

* ``task_ids`` on ``Role`` links each worker role to the planned task
  IDs it is responsible for. This enables topologically-ordered agent
  execution derived from the ``ProjectPlan`` dependency graph.
"""

try:
    from pydantic import BaseModel, ConfigDict, Field
except ImportError:
    class BaseModel:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

        def model_dump(self):
            return self.__dict__

        @classmethod
        def model_validate(cls, data):
            if isinstance(data, cls):
                return data
            return cls(**data)

    def ConfigDict(**kwargs):
        return kwargs

    def Field(*args, default=None, default_factory=None, description="", **kwargs):
        if default_factory is not None:
            return default_factory()
        return default


# ============================================================
# ROLE (returned by the agent-spec generator)
# ============================================================

class Role(BaseModel):
    """Specification for one worker agent."""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(
        description="Short, specific name of the agent role."
    )

    task_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Task IDs from the approved ProjectPlan that this agent owns. "
            "Must reference valid task_id values from the plan."
        ),
    )

    input: str = Field(
        description=(
            "Exact requirements and responsibilities assigned to this worker, "
            "derived from the tasks it owns in the approved plan."
        )
    )

    output: str = Field(
        description=(
            "Concrete work products this worker must create or modify, such as "
            "files, code, configuration, APIs, tests, or other deliverables. "
            "Must be specific and verifiable."
        )
    )

    tools: list[str] = Field(
        description=(
            "Exact names of tools this worker needs. "
            "Use only names from AVAILABLE TOOLS."
        )
    )

    evaluation_criteria: list[str] = Field(
        description=(
            "Specific, observable, independently verifiable criteria for this "
            "worker's work product. Each criterion must correspond to a concrete "
            "artifact (file, endpoint, test result) that can be checked in the "
            "workspace."
        )
    )


# ============================================================
# ROLE-LIST (returned by the workforce architect)
# ============================================================

class ListRoles(BaseModel):
    """Minimum set of distinct developer roles for the approved plan."""

    model_config = ConfigDict(extra="forbid")

    roles: list[str] = Field(
        description="List of minimum roles required to accomplish the task."
    )


# ============================================================
# EVALUATION RESULT (returned by the evaluator)
# ============================================================

class CriterionResult(BaseModel):
    """Evaluation outcome for a single criterion."""

    model_config = ConfigDict(extra="forbid")

    criterion: str = Field(
        description=(
            "The evaluation criterion being checked. "
            "Copy it exactly as supplied."
        )
    )

    passed: bool = Field(
        description="True if the criterion is satisfied by workspace evidence."
    )

    evidence: str = Field(
        description=(
            "Concrete evidence from the workspace used to evaluate this "
            "criterion. Quote file contents or describe files observed. "
            "Never invent evidence."
        )
    )

    reason: str = Field(
        description="Explanation of why the criterion passed or failed."
    )

    fix_instruction: str = Field(
        description=(
            "If the criterion failed, a concrete instruction describing what "
            "the worker must inspect or repair. Return an empty string if the "
            "criterion passed."
        )
    )


class EvaluationResult(BaseModel):
    """Complete evaluation of one agent's output."""

    model_config = ConfigDict(extra="forbid")

    results: list[CriterionResult] = Field(
        description="Exactly one result for every evaluation criterion."
    )

    overall_passed: bool = Field(
        description=(
            "Informational only. The application calculates the final "
            "pass/fail decision itself."
        )
    )
