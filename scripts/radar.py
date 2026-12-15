import html
import json
import os
import smtplib
import time
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Literal

import feedparser
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# --- Configuration ---
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GMAIL_USER = os.environ["GMAIL_USER"]
GMAIL_APP_PASSWORD = os.environ["GMAIL_APP_PASSWORD"]
ALERT_EMAIL_TO = os.environ["ALERT_EMAIL_TO"]

MODEL_NAME = "gemini-4-hydrogen"
MIN_IMPACT_SCORE = 7
MAX_ITEMS_PER_FEED = 3
MAX_ARCHIVE_ITEMS = 300

SEEN_PATH = Path("data/seen.json")
NEWS_PATH = Path("docs/data/news.json")

FEEDS = {
    "VFX": [
        "https://beforesandafters.com/feed/",
        "https://www.fxguide.com/feed/",
        "https://www.artofvfx.com/feed/",
    ],
    "AI": [
        "https://huggingface.co/blog/feed.xml",
        "https://openai.com/news/rss.xml",
        "https://deepmind.google/blog/rss.xml",
        "https://simonwillison.net/atom/everything/",
    ],
    "Filmmaking": [
        "https://nofilmschool.com/feeds/all",
        "https://www.provideocoalition.com/feed/",
        "https://blog.frame.io/feed/",
    ],
    "Tech": [
        "https://feeds.arstechnica.com/arstechnica/technology-lab",
        "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml",
    ],
}


class InnovationEval(BaseModel):
    is_major_innovation: bool = Field(
        description="True ONLY for major tools, models, VFX/filmmaking releases, or tech breakthroughs. False for rumors, minor patches, opinion pieces, or clickbait."
    )
    impact_score: int = Field(description="1 to 10 score of real-world significance.")
    category: Literal["VFX", "AI", "Filmmaking", "Tech"]
    viral_hook: str = Field(
        description="A punchy 1-sentence opening hook in English (under 15 words) designed to stop scrolling in the first 3 seconds."
    )
    summary_and_context: str = Field(
        description="2 crisp sentences in English: what launched and the quick backstory so anyone understands why it is a big deal."
    )
    real_life_example: str = Field(
        description="1 concrete, relatable real-life scenario showing how this changes everyday life, work, or content creation."
    )
    pros: list[str] = Field(description="2 sharp, concrete advantages.")
    cons: list[str] = Field(description="2 honest limitations, catches, or risks.")
    visual_cue: str = Field(
        description="1 specific visual/B-roll idea to show on screen while speaking to maximize viewer retention."
    )
    comment_cta: str = Field(
        description="1 short, thought-provoking question at the end to spark comments and debate."
    )
    tags: list[str] = Field(description="2 to 4 short tags, e.g. ['Open Source', 'Compositing', 'Video Gen'].")


def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def analyze_article(client: genai.Client, title: str, summary: str, default_cat: str) -> InnovationEval | None:
    prompt = f"""
You are a sharp technical editor and viral short-form video strategist covering VFX, AI, Filmmaking, and Tech.
Evaluate this article and return structured JSON in clear, punchy English ready for a 45-60 second YouTube Short or Instagram Reel.

Default Category: {default_cat}
Title: {title}
Excerpt: {summary[:1500]}

Rules:
- Reject clickbait, listicles, corporate drama, minor bug fixes, and unverified rumors (score <= 5).
- Approve genuinely new tools, open-source models, VFX/3D software updates, camera/hardware innovations, and practical research breakthroughs (score 7-10).
- Write the viral_hook to create immediate curiosity or surprise without sounding fake.
- Make the real_life_example concrete and relatable for everyday people, creators, or filmmakers.
- Give honest pros AND cons so the video feels balanced and sparks discussion in the comments.
"""
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=InnovationEval,
                temperature=0.3,
            ),
        )
        return InnovationEval.model_validate_json(response.text)
    except Exception as e:
        print(f"Gemini error on '{title}': {e}")
        return None


def send_email_digest(items: list[dict]):
    if not items:
        return

    count = len(items)
    top_title = items[0]["title"]
    subject = (
        f"🚀 [{items[0]['category']}] {top_title}"
        if count == 1
        else f"🚀 {count} New Video-Ready Breakthroughs: {top_title} & more"
    )

    cards_html = []
    plain_lines = []

    for item in items:
        tags_str = " ".join(f"#{t.replace(' ', '')}" for t in item["tags"])
        pros_html = "".join(f"<li>{html.escape(p)}</li>" for p in item.get("pros", []))
        cons_html = "".join(f"<li>{html.escape(c)}</li>" for c in item.get("cons", []))

        cards_html.append(f"""
        <div style="border:1px solid #e4e4e7; border-radius:12px; padding:18px; margin-bottom:18px; background:#ffffff;">
          <div style="font-size:12px; color:#6366f1; font-weight:700; margin-bottom:6px;">
            {html.escape(item['category'])} &bull; Impact {item['impact_score']}/10
          </div>
          <h2 style="margin:0 0 12px 0; font-size:18px; line-height:1.3;">
            <a href="{html.escape(item['link'])}" style="color:#18181b; text-decoration:none;">
              {html.escape(item['title'])}
            </a>
          </h2>

          <div style="background:#fef3c7; border-left:4px solid #f59e0b; padding:10px 12px; border-radius:6px; margin-bottom:12px; font-size:14px; color:#78350f;">
            <strong>3-Sec Hook:</strong> &ldquo;{html.escape(item['viral_hook'])}&rdquo;
          </div>

          <p style="margin:0 0 8px 0; font-size:14px; color:#27272a;">
            <strong>Summary &amp; Context:</strong> {html.escape(item['summary_and_context'])}
          </p>
          <p style="margin:0 0 10px 0; font-size:14px; color:#27272a;">
            <strong>Real-Life Example:</strong> {html.escape(item['real_life_example'])}
          </p>

          <table style="width:100%; border-collapse:collapse; margin-bottom:12px; font-size:13px;">
            <tr>
              <td style="width:50%; vertical-align:top; padding:8px; background:#ecfdf5; border-radius:6px;">
                <strong style="color:#065f46;">Pros</strong>
                <ul style="margin:6px 0 0 16px; padding:0; color:#064e3b;">{pros_html}</ul>
              </td>
              <td style="width:8px;"></td>
              <td style="width:50%; vertical-align:top; padding:8px; background:#fef2f2; border-radius:6px;">
                <strong style="color:#991b1b;">Cons / Catch</strong>
                <ul style="margin:6px 0 0 16px; padding:0; color:#7f1d1d;">{cons_html}</ul>
              </td>
            </tr>
          </table>

          <p style="margin:0 0 8px 0; font-size:13px; color:#312e81; background:#eef2ff; padding:10px; border-radius:6px;">
            <strong>Visual / B-Roll Cue:</strong> {html.escape(item['visual_cue'])}<br/>
            <strong>Comment CTA:</strong> {html.escape(item['comment_cta'])}
          </p>

          <div style="font-size:12px; color:#71717a; margin-top:8px;">
            {html.escape(tags_str)} &bull;
            <a href="{html.escape(item['link'])}" style="color:#4f46e5;">Read Source &rarr;</a>
          </div>
        </div>
        """)

        pros_txt = "; ".join(item.get("pros", []))
        cons_txt = "; ".join(item.get("cons", []))
        plain_lines.append(
            f"[{item['category']} | {item['impact_score']}/10] {item['title']}\n"
            f"3-Sec Hook: {item['viral_hook']}\n"
            f"Summary & Context: {item['summary_and_context']}\n"
            f"Real-Life Example: {item['real_life_example']}\n"
            f"Pros: {pros_txt}\n"
            f"Cons: {cons_txt}\n"
            f"Visual Cue: {item['visual_cue']}\n"
            f"Comment CTA: {item['comment_cta']}\n"
            f"Link: {item['link']}\n"
        )

    html_body = f"""
    <html>
      <body style="font-family:Inter,Arial,sans-serif; background:#f4f4f5; padding:20px; margin:0;">
        <div style="max-width:660px; margin:0 auto;">
          <h1 style="font-size:20px; color:#18181b; margin-bottom:16px;">Innovation Radar &mdash; Creator Brief</h1>
          {''.join(cards_html)}
        </div>
      </body>
    </html>
    """

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = f"Innovation Radar <{GMAIL_USER}>"
    msg["To"] = ALERT_EMAIL_TO
    msg.attach(MIMEText("\n---\n".join(plain_lines), "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        server.send_message(msg)


def main():
    client = genai.Client(api_key=GEMINI_API_KEY)
    seen_urls: list[str] = load_json(SEEN_PATH, [])
    seen_set = set(seen_urls)
    news_archive: list[dict] = load_json(NEWS_PATH, [])

    new_items = []

    for category, urls in FEEDS.items():
        for feed_url in urls:
            try:
                parsed = feedparser.parse(feed_url)
            except Exception as e:
                print(f"Feed error ({feed_url}): {e}")
                continue

            for entry in parsed.entries[:MAX_ITEMS_PER_FEED]:
                link = entry.get("link", "").strip()
                title = entry.get("title", "").strip()
                summary = entry.get("summary", entry.get("description", "")).strip()

                if not link or link in seen_set:
                    continue

                seen_set.add(link)
                seen_urls.append(link)

                eval_result = analyze_article(client, title, summary, category)
                time.sleep(2)

                if not eval_result:
                    continue

                if eval_result.is_major_innovation and eval_result.impact_score >= MIN_IMPACT_SCORE:
                    record = {
                        "id": str(abs(hash(link))),
                        "title": title,
                        "link": link,
                        "source": parsed.feed.get("title", feed_url),
                        "category": eval_result.category,
                        "impact_score": eval_result.impact_score,
                        "viral_hook": eval_result.viral_hook,
                        "summary_and_context": eval_result.summary_and_context,
                        "real_life_example": eval_result.real_life_example,
                        "pros": eval_result.pros,
                        "cons": eval_result.cons,
                        "visual_cue": eval_result.visual_cue,
                        "comment_cta": eval_result.comment_cta,
                        "tags": eval_result.tags,
                        "published_at": datetime.now(timezone.utc).isoformat(),
                    }
                    news_archive.insert(0, record)
                    new_items.append(record)
                    print(f"APPROVED ({eval_result.impact_score}/10): {title}")
                else:
                    print(f"SKIPPED ({eval_result.impact_score}/10): {title}")

    save_json(SEEN_PATH, seen_urls[-2000:])
    save_json(NEWS_PATH, news_archive[:MAX_ARCHIVE_ITEMS])

    if new_items:
        send_email_digest(new_items)
    print(f"Run complete. Approved & emailed: {len(new_items)}")


if __name__ == "__main__":
    main()
