from pathlib import Path
from typing import List, Dict, Optional

from app.models import Message
from app import config


def load_system_prompt() -> str:
    prompt_path = config.BASE_DIR / "prompts" / "system_prompt.txt"
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


def load_few_shot_examples() -> str:
    examples = []
    prompts_dir = config.BASE_DIR / "prompts"

    example_files = [
        "clarify_examples.txt",
        "compare_examples.txt",
        "refuse_examples.txt"
    ]

    for filename in example_files:
        filepath = prompts_dir / filename
        if filepath.exists():
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
                examples.append(content)

    return "\n\n".join(examples)


class PromptBuilder:
    def __init__(self, system_prompt_template: str):
        self.template = system_prompt_template
        self.few_shot_examples = load_few_shot_examples()

    def build_system_prompt(self, retrieved_items: List[dict]) -> str:
        catalog_lines = []
        for i, item in enumerate(retrieved_items, 1):
            line = f"[{i}] {item['name']} | Type: {item['test_type']} | URL: {item['url']}"
            if item.get("description"):
                line += f" | {item['description'][:200]}"
            if item.get("duration_minutes"):
                line += f" | Duration: {item['duration_minutes']}min"
            if item.get("remote_testing") is not None:
                line += f" | Remote: {'Yes' if item['remote_testing'] else 'No'}"
            catalog_lines.append(line)

        catalog_context = "\n".join(catalog_lines)
        prompt = self.template.replace("{catalog_context}", catalog_context)

        if self.few_shot_examples:
            examples_section = f"\n\n━━━ FEW-SHOT EXAMPLES ━━━\n{self.few_shot_examples}\n"
            prompt = prompt.replace("━━━ AVAILABLE CATALOG ━━━", f"{examples_section}\n━━━ AVAILABLE CATALOG ━━━")

        return prompt

    def build_messages(
        self,
        conversation: List[Message],
        system_prompt: str
    ) -> List[dict]:
        messages = [{"role": "system", "content": system_prompt}]
        for msg in conversation:
            messages.append({"role": msg.role, "content": msg.content})
        return messages

    def build_query_from_history(self, messages: List[Message], filters: Dict) -> str:
        query_parts = []
        
        if filters.get("role"):
            query_parts.append(str(filters["role"]))
        if filters.get("domain"):
            query_parts.append(str(filters["domain"]))
        
        user_messages = [m.content for m in messages if m.role == "user"]
        last_three_messages = user_messages[-3:] if len(user_messages) >= 3 else user_messages
        
        for msg in last_three_messages:
            if msg.strip():
                query_parts.append(msg.strip())
        
        if query_parts:
            return " ".join(query_parts)
        
        return user_messages[-1] if user_messages else ""
