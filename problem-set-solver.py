#!/usr/bin/env python3
"""
Problem Set Solver using Claude Sonnet 4.5 with Extended Thinking

This script takes a PDF problem set, intelligently splits it into individual problems,
and solves each problem using concurrent Claude API calls with extended thinking enabled.
"""

import base64
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import List, Any
from datetime import datetime
from dataclasses import dataclass
import anthropic
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.panel import Panel
from rich.table import Table
from dotenv import load_dotenv

# Load env vars from .env file if present
load_dotenv()

# Initialize rich console for beautiful CLI output
console = Console()


@dataclass
class Problem:
    """Represents a single problem from the problem set"""
    number: int
    text: str
    raw_content: str


@dataclass
class Solution:
    """Represents a solution to a problem"""
    problem_number: int
    answer: str
    thinking_summary: str
    full_response: str


class ProblemSetSolver:
    """Main class for processing and solving problem sets"""

    def __init__(self, api_key: str = None):
        """Initialize the solver with Anthropic API key"""
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not found. Please set it as an environment variable "
                "or pass it to the constructor."
            )
        self.client = anthropic.AsyncAnthropic(api_key=self.api_key)
        self.model = "claude-sonnet-4-5"

    async def extract_and_split_problems(self, pdf_path: str) -> List[Problem]:
        """
        Use Claude to intelligently extract and split the PDF into individual problems.
        This makes the solution format-agnostic and robust to different PDF layouts.
        """
        console.print("\n[bold cyan]📄 Reading PDF file...[/bold cyan]")

        # Read and encode PDF
        with open(pdf_path, "rb") as pdf_file:
            pdf_data = base64.standard_b64encode(
                pdf_file.read()).decode("utf-8")

        console.print(
            "[bold cyan]🤖 Analyzing PDF structure with Claude...[/bold cyan]")

        # Ask Claude to split the PDF into individual problems
        splitting_prompt = """Please analyze this problem set PDF and extract each individual problem.

For each problem, provide:
1. The problem number
2. The complete problem text
3. Any additional context needed to solve it

Return your response as a JSON array with this structure:
[
  {
    "problem_number": 1,
    "problem_text": "full text of the problem",
    "raw_content": "any additional context or data"
  },
  ...
]

Be thorough - include all parts of multi-part problems, all given data, and any constraints mentioned.
Do not skip any problems. If problems reference data sets defined earlier, include that information."""

        response = await self.client.messages.create(
            model=self.model,
            max_tokens=8000,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf_data
                            }
                        },
                        {
                            "type": "text",
                            "text": splitting_prompt
                        }
                    ]
                }
            ]
        )

        # Extract JSON from response
        response_text = response.content[0].text

        # Parse JSON - handle markdown code blocks if present
        json_text = response_text
        if "```json" in response_text:
            json_text = response_text.split(
                "```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            json_text = response_text.split("```")[1].split("```")[0].strip()

        try:
            problems_data = json.loads(json_text)
        except json.JSONDecodeError as e:
            console.print(
                f"[bold red]Error parsing JSON response: {e}[/bold red]")
            console.print(f"[yellow]Raw response:[/yellow]\n{response_text}")
            raise

        # Convert to Problem objects
        problems = [
            Problem(
                number=p["problem_number"],
                text=p["problem_text"],
                raw_content=p.get("raw_content", "")
            )
            for p in problems_data
        ]

        console.print(
            f"[bold green]✓ Successfully extracted {len(problems)} problems[/bold green]\n")
        return problems

    async def solve_problem(self, problem: Problem, progress: Progress, task_id: Any) -> Solution:
        """
        Solve a single problem using Claude with extended thinking enabled.
        """
        # Update progress
        progress.update(
            task_id, description=f"[cyan]Problem {problem.number}[/cyan]")

        solving_prompt = f"""Please solve the following problem. Show your work and provide a clear final answer.

Problem {problem.number}:
{problem.text}

{problem.raw_content if problem.raw_content else ""}

Provide a step-by-step solution and clearly state your final answer. 
For any complex math specifically where you need a calculator (such as decimals, high numbers, etc.) utilize your built-in code interpreter. 
Use this step by step as you work through the problem, do not write one big code block for everything. 
If rounding is requested not perform any intermediate rounding, only round the final answer as specified."""

        try:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=16000,
                thinking={
                    "type": "enabled",
                    "budget_tokens": 10000  # Allow substantial thinking for complex problems
                },
                messages=[
                    {
                        "role": "user",
                        "content": solving_prompt
                    }
                ]
            )

            # Extract thinking and answer
            thinking_summary = ""
            answer_text = ""

            for block in response.content:
                if block.type == "thinking":
                    thinking_summary = block.thinking
                elif block.type == "text":
                    answer_text = block.text

            solution = Solution(
                problem_number=problem.number,
                answer=answer_text,
                thinking_summary=thinking_summary,
                full_response=str(response.content)
            )

            # Update progress
            progress.update(task_id, advance=1)

            return solution

        except Exception as e:
            console.print(
                f"[bold red]Error solving problem {problem.number}: {e}[/bold red]")
            progress.update(task_id, advance=1)
            return Solution(
                problem_number=problem.number,
                answer=f"Error: {str(e)}",
                thinking_summary="",
                full_response=""
            )

    async def solve_all_problems(self, problems: List[Problem]) -> List[Solution]:
        """
        Solve all problems concurrently with progress tracking.
        """
        console.print(
            "\n[bold cyan]🧮 Solving problems with Claude Sonnet 4.5 + Extended Thinking...[/bold cyan]\n")

        solutions = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:

            # Create a task for overall progress
            overall_task = progress.add_task(
                "[cyan]Overall Progress",
                total=len(problems)
            )

            # Create tasks concurrently
            tasks = [
                self.solve_problem(problem, progress, overall_task)
                for problem in problems
            ]

            # Wait for all tasks to complete
            solutions = await asyncio.gather(*tasks)

        # Sort solutions by problem number
        solutions.sort(key=lambda x: x.problem_number)

        console.print("\n[bold green]✓ All problems solved![/bold green]\n")
        return solutions

    def format_output(self, solutions: List[Solution], output_format: str = "markdown") -> str:
        """
        Format the solutions into a readable output.
        """
        if output_format == "markdown":
            output = f"# Problem Set Solutions\n"
            output += f"*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n"
            output += "---\n\n"

            for solution in solutions:
                output += f"## Problem {solution.problem_number}\n\n"

                if solution.thinking_summary:
                    output += f"### Thinking Process\n"
                    output += f"```\n{solution.thinking_summary[:500]}...\n```\n\n"
                    output += "*Note: Thinking summary truncated for brevity*\n\n"

                output += f"### Solution\n\n"
                output += f"{solution.answer}\n\n"
                output += "---\n\n"

            return output

        elif output_format == "json":
            return json.dumps(
                [
                    {
                        "problem_number": s.problem_number,
                        "answer": s.answer,
                        "thinking_summary": s.thinking_summary
                    }
                    for s in solutions
                ],
                indent=2
            )

        else:
            raise ValueError(f"Unknown output format: {output_format}")

    def display_solutions(self, solutions: List[Solution]):
        """
        Display solutions in a nice table format in the CLI.
        """
        table = Table(title="Problem Set Solutions",
                      show_header=True, header_style="bold magenta")
        table.add_column("Problem #", style="cyan", justify="center", width=10)
        table.add_column("Answer", style="green", width=80)

        for solution in solutions:
            # Extract just the final answer if possible
            answer_preview = solution.answer[:200] + "..." if len(
                solution.answer) > 200 else solution.answer
            table.add_row(str(solution.problem_number), answer_preview)

        console.print(table)


async def main():
    """Main entry point for the script"""

    # Display welcome banner
    console.print(Panel.fit(
        "[bold cyan]Problem Set Solver[/bold cyan]\n"
        "[dim]Using Claude Sonnet 4.5 with Extended Thinking[/dim]",
        border_style="cyan"
    ))

    # Check for PDF path argument
    if len(sys.argv) < 2:
        console.print("\n[bold red]Error: No PDF file specified[/bold red]")
        console.print(
            "[yellow]Usage:[/yellow] python problem_set_solver.py <path_to_pdf>")
        console.print(
            "[yellow]Example:[/yellow] python problem_set_solver.py stats_ps1_winter26.pdf\n")
        sys.exit(1)

    pdf_path = sys.argv[1]

    # Validate PDF exists
    if not Path(pdf_path).exists():
        console.print(
            f"\n[bold red]Error: PDF file not found: {pdf_path}[/bold red]\n")
        sys.exit(1)

    try:
        # Initialize solver
        solver = ProblemSetSolver()

        # Step 1: Extract and split problems
        problems = await solver.extract_and_split_problems(pdf_path)

        # Show extracted problems
        console.print("[bold]Extracted Problems:[/bold]")
        for p in problems:
            console.print(
                f"  [cyan]Problem {p.number}:[/cyan] {p.text[:100]}...")

        # Step 2: Solve all problems concurrently
        solutions = await solver.solve_all_problems(problems)

        # Step 3: Display solutions
        console.print("\n")
        solver.display_solutions(solutions)

        # Step 4: Save to file
        output_path = Path(pdf_path).stem + "_solutions.md"
        markdown_output = solver.format_output(solutions, "markdown")

        with open(output_path, "w") as f:
            f.write(markdown_output)

        console.print(
            f"\n[bold green]✓ Solutions saved to: {output_path}[/bold green]")

        # Also save JSON version
        json_output_path = Path(pdf_path).stem + "_solutions.json"
        json_output = solver.format_output(solutions, "json")

        with open(json_output_path, "w") as f:
            f.write(json_output)

        console.print(
            f"[bold green]✓ JSON data saved to: {json_output_path}[/bold green]\n")

    except KeyboardInterrupt:
        console.print(
            "\n\n[bold yellow]⚠ Operation cancelled by user[/bold yellow]\n")
        sys.exit(0)
    except Exception as e:
        console.print(f"\n[bold red]Error: {e}[/bold red]\n")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")
        sys.exit(1)


if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main())
