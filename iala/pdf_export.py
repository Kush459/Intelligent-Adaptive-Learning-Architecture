from __future__ import annotations

from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


def build_roadmap_pdf(
    roadmap: dict[str, Any],
) -> BytesIO:
    """
    Generate a PDF from a persisted IALA roadmap.

    The PDF follows the same hierarchy used by the application:

        Learner Profile
            ↓
        Weeks
            ↓
        Days
            ↓
        Subtopics
            ↓
        Resources
            ↓
        Practice Tasks
            ↓
        Checkpoints
    """

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="IALA Adaptive Learning Roadmap",
        author="IALA",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "IALATitle",
        parent=styles["Title"],
        fontSize=22,
        leading=27,
        alignment=TA_CENTER,
        spaceAfter=12,
    )

    subtitle_style = ParagraphStyle(
        "IALASubtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#596579"),
        alignment=TA_CENTER,
        spaceAfter=18,
    )

    week_style = ParagraphStyle(
        "IALAWeek",
        parent=styles["Heading2"],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#18265A"),
        spaceBefore=10,
        spaceAfter=8,
    )

    day_style = ParagraphStyle(
        "IALADay",
        parent=styles["Heading3"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#3730A3"),
        spaceBefore=8,
        spaceAfter=5,
    )

    subtopic_style = ParagraphStyle(
        "IALASubtopic",
        parent=styles["Heading4"],
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#182235"),
        spaceBefore=5,
        spaceAfter=3,
    )

    normal_style = ParagraphStyle(
        "IALANormal",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        spaceAfter=4,
    )

    small_style = ParagraphStyle(
        "IALASmall",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#596579"),
    )

    checkpoint_style = ParagraphStyle(
        "IALACheckpoint",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#92400E"),
    )

    story = []

    # ---------------------------------------------------------------
    # PROFILE
    # ---------------------------------------------------------------

    profile = roadmap.get(
        "profile",
        {},
    )

    subject = profile.get(
        "subject",
        "Learning Roadmap",
    )

    current_level = profile.get(
        "current_level",
        "beginner",
    )

    target_level = profile.get(
        "target_level",
        "intermediate",
    )

    duration_days = profile.get(
        "duration_days",
        "",
    )

    study_hours = profile.get(
        "study_hours_per_day",
        "",
    )

    story.append(
        Paragraph(
            "IALA Learning Roadmap",
            title_style,
        )
    )

    story.append(
        Paragraph(
            f"<b>{_escape(subject)}</b>",
            subtitle_style,
        )
    )

    profile_data = [
        [
            Paragraph("<b>Current Level</b>", normal_style),
            Paragraph(
                _escape(str(current_level)),
                normal_style,
            ),
        ],
        [
            Paragraph("<b>Target Level</b>", normal_style),
            Paragraph(
                _escape(str(target_level)),
                normal_style,
            ),
        ],
        [
            Paragraph("<b>Duration</b>", normal_style),
            Paragraph(
                f"{_escape(str(duration_days))} days",
                normal_style,
            ),
        ],
        [
            Paragraph("<b>Study Time</b>", normal_style),
            Paragraph(
                f"{_escape(str(study_hours))} hours/day",
                normal_style,
            ),
        ],
    ]

    profile_table = Table(
        profile_data,
        colWidths=[
            42 * mm,
            125 * mm,
        ],
    )

    profile_table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (0, -1),
                    colors.HexColor("#EEF2FF"),
                ),
                (
                    "BOX",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.HexColor("#D7DDEA"),
                ),
                (
                    "INNERGRID",
                    (0, 0),
                    (-1, -1),
                    0.25,
                    colors.HexColor("#E5E7EB"),
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP",
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
            ]
        )
    )

    story.append(profile_table)
    story.append(Spacer(1, 8 * mm))

    # ---------------------------------------------------------------
    # CURRICULUM
    # ---------------------------------------------------------------

    curriculum = roadmap.get(
        "curriculum",
        {},
    )

    weeks = curriculum.get(
        "weeks",
        [],
    )

    if not weeks:
        story.append(
            Paragraph(
                "No detailed curriculum is available.",
                normal_style,
            )
        )

    for week_index, week in enumerate(
        weeks
    ):

        if week_index > 0:
            story.append(
                Spacer(
                    1,
                    5 * mm,
                )
            )

        week_number = week.get(
            "week_number",
            week_index + 1,
        )

        week_title = week.get(
            "week_title",
            week.get(
                "title",
                "Learning Week",
            ),
        )

        story.append(
            Paragraph(
                f"Week {week_number}: "
                f"{_escape(str(week_title))}",
                week_style,
            )
        )

        goal = week.get(
            "goal",
            "",
        )

        if goal:
            story.append(
                Paragraph(
                    f"<b>Goal:</b> "
                    f"{_escape(str(goal))}",
                    normal_style,
                )
            )

        difficulty = week.get(
            "difficulty",
            "",
        )

        if difficulty:
            story.append(
                Paragraph(
                    f"<b>Difficulty:</b> "
                    f"{_escape(str(difficulty))}",
                    normal_style,
                )
            )

        prerequisites = week.get(
            "prerequisites",
            [],
        )

        if prerequisites:
            story.append(
                Paragraph(
                    "<b>Prerequisites:</b> "
                    + ", ".join(
                        _escape(str(item))
                        for item in prerequisites
                    ),
                    normal_style,
                )
            )

        # -----------------------------------------------------------
        # DAYS
        # -----------------------------------------------------------

        days = week.get(
            "days",
            [],
        )

        for day in days:

            day_number = day.get(
                "day_number",
                "",
            )

            day_title = day.get(
                "title",
                "Learning Day",
            )

            story.append(
                Paragraph(
                    f"Day {day_number}: "
                    f"{_escape(str(day_title))}",
                    day_style,
                )
            )

            day_goal = day.get(
                "goal",
                "",
            )

            if day_goal:
                story.append(
                    Paragraph(
                        f"<b>Goal:</b> "
                        f"{_escape(str(day_goal))}",
                        normal_style,
                    )
                )

            # -------------------------------------------------------
            # SUBTOPICS
            # -------------------------------------------------------

            subtopics = day.get(
                "subtopics",
                [],
            )

            for subtopic in subtopics:

                title = subtopic.get(
                    "title",
                    "Subtopic",
                )

                story.append(
                    Paragraph(
                        _escape(str(title)),
                        subtopic_style,
                    )
                )

                description = subtopic.get(
                    "description",
                    "",
                )

                if description:
                    story.append(
                        Paragraph(
                            _escape(
                                str(description)
                            ),
                            normal_style,
                        )
                    )

                estimated_hours = subtopic.get(
                    "estimated_hours"
                )

                if estimated_hours is not None:
                    story.append(
                        Paragraph(
                            f"<b>Estimated time:</b> "
                            f"{_escape(str(estimated_hours))} hours",
                            small_style,
                        )
                    )

                # ---------------------------------------------------
                # LEARNING OBJECTIVES
                # ---------------------------------------------------

                objectives = subtopic.get(
                    "learning_objectives",
                    [],
                )

                if objectives:
                    story.append(
                        Paragraph(
                            "<b>Learning objectives</b>",
                            normal_style,
                        )
                    )

                    for objective in objectives:
                        story.append(
                            Paragraph(
                                f"• {_escape(str(objective))}",
                                normal_style,
                            )
                        )

                # ---------------------------------------------------
                # RESOURCES
                # ---------------------------------------------------

                resources = subtopic.get(
                    "resources",
                    [],
                )

                if resources:
                    story.append(
                        Paragraph(
                            "<b>Resources</b>",
                            normal_style,
                        )
                    )

                    for resource in resources:

                        resource_title = resource.get(
                            "title",
                            "Resource",
                        )

                        resource_type = resource.get(
                            "type",
                            "resource",
                        )

                        resource_url = resource.get(
                            "url",
                            "",
                        )

                        text = (
                            f"• "
                            f"<b>{_escape(str(resource_type))}:</b> "
                            f"{_escape(str(resource_title))}"
                        )

                        if resource_url:
                            text += (
                                f"<br/>"
                                f"<font size='7'>"
                                f"{_escape(str(resource_url))}"
                                f"</font>"
                            )

                        story.append(
                            Paragraph(
                                text,
                                normal_style,
                            )
                        )

                # ---------------------------------------------------
                # PRACTICE
                # ---------------------------------------------------

                practice = subtopic.get(
                    "practice_tasks",
                    [],
                )

                if practice:
                    story.append(
                        Paragraph(
                            "<b>Practice tasks</b>",
                            normal_style,
                        )
                    )

                    for task in practice:
                        story.append(
                            Paragraph(
                                f"• {_escape(str(task))}",
                                normal_style,
                            )
                        )

            # -------------------------------------------------------
            # CHECKPOINT
            # -------------------------------------------------------

            checkpoint = day.get(
                "checkpoint",
                "",
            )

            if checkpoint:

                checkpoint_table = Table(
                    [
                        [
                            Paragraph(
                                f"<b>Checkpoint:</b> "
                                f"{_escape(str(checkpoint))}",
                                checkpoint_style,
                            )
                        ]
                    ],
                    colWidths=[
                        167 * mm
                    ],
                )

                checkpoint_table.setStyle(
                    TableStyle(
                        [
                            (
                                "BACKGROUND",
                                (0, 0),
                                (-1, -1),
                                colors.HexColor(
                                    "#FFFBEB"
                                ),
                            ),
                            (
                                "BOX",
                                (0, 0),
                                (-1, -1),
                                0.5,
                                colors.HexColor(
                                    "#FDE68A"
                                ),
                            ),
                            (
                                "LEFTPADDING",
                                (0, 0),
                                (-1, -1),
                                7,
                            ),
                            (
                                "RIGHTPADDING",
                                (0, 0),
                                (-1, -1),
                                7,
                            ),
                            (
                                "TOPPADDING",
                                (0, 0),
                                (-1, -1),
                                6,
                            ),
                            (
                                "BOTTOMPADDING",
                                (0, 0),
                                (-1, -1),
                                6,
                            ),
                        ]
                    )
                )

                story.append(
                    checkpoint_table
                )

            story.append(
                Spacer(
                    1,
                    3 * mm,
                )
            )

    # ---------------------------------------------------------------
    # FOOTER / DISCLAIMER
    # ---------------------------------------------------------------

    story.append(
        Spacer(
            1,
            5 * mm,
        )
    )

    story.append(
        Paragraph(
            "<b>IALA Adaptation Note</b>",
            week_style,
        )
    )

    story.append(
        Paragraph(
            "The roadmap combines AI-generated curriculum "
            "planning with deterministic probability-based "
            "adaptation. Quiz performance is used to update "
            "learner mastery through Bayesian estimation and "
            "re-optimize the learning plan.",
            normal_style,
        )
    )

    story.append(
        Paragraph(
            "All probabilities are model-estimated from "
            "transparent application assumptions, not empirical "
            "predictions of real-world learner success.",
            small_style,
        )
    )

    document.build(
        story,
        onFirstPage=_draw_page_number,
        onLaterPages=_draw_page_number,
    )

    buffer.seek(0)

    return buffer


def _escape(value: str) -> str:
    """
    Escape text for ReportLab Paragraph markup.
    """

    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _draw_page_number(
    canvas,
    document,
):
    """
    Add a small footer with the page number.
    """

    canvas.saveState()

    canvas.setFont(
        "Helvetica",
        8,
    )

    canvas.setFillColor(
        colors.HexColor("#596579")
    )

    canvas.drawRightString(
        A4[0] - 16 * mm,
        8 * mm,
        f"IALA • Page {document.page}",
    )

    canvas.restoreState()