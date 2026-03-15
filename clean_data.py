import json
import re

INPUT_FILE = "scraped_docs.jsonl"
OUTPUT_FILE = "cleaned_docs.jsonl"

def clean_markdown(text):
    # 1. Remove the standard Kubernetes "Feedback" trailing footer
    feedback_marker1 = "## Feedback\nWas this page helpful"
    feedback_marker2 = "## Feedback"
    
    if feedback_marker1 in text:
        text = text.split(feedback_marker1)[0]
    elif feedback_marker2 in text:
        # Sometimes it's just the header without the exact polling text
        text = text.split(feedback_marker2)[0]
        
    # 2. Fix the markdown notes (they appear as #### Note: instead of blockquotes)
    text = re.sub(r'#### Note:\n', r'> **Note:**\n> ', text)
    text = re.sub(r'#### Warning:\n', r'> **Warning:**\n> ', text)
    text = re.sub(r'#### Caution:\n', r'> **Caution:**\n> ', text)
    
    # 3. Handle Mermaid diagram definitions that leaked out as plaintext (heuristic)
    # Often they start with things like "flowchart LR" or "sequenceDiagram"
    # To be extremely safe, we won't try too hard since Mermaid syntax varies wildly
    # but we can try removing common stray lines or wrap if obvious.
    # For now, stripping out exactly lines matching "flowchart" or "sequenceDiagram" is too aggressive.
    
    # Strip excessive newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()

def process():
    print(f"Cleaning docs from {INPUT_FILE} -> {OUTPUT_FILE}")
    processed = 0
    with open(INPUT_FILE, 'r', encoding='utf-8') as f_in, \
         open(OUTPUT_FILE, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            data = json.loads(line)
            data["content"] = clean_markdown(data["content"])
            f_out.write(json.dumps(data, ensure_ascii=False) + '\n')
            processed += 1
            
    print(f"Cleaned {processed} documents.")

if __name__ == "__main__":
    process()
