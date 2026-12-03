"""UI regression checks; no Streamlit or live Ollama needed."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workspace_ui import summary_blocks


def test_mixed_inline_summary_labels_become_separate_reading_sections():
    original = ('Depth creates an optimization challenge. '
                'Original Technical Mechanism: Shortcut connections add the input to residual output. '
                'Experimental Design: The researchers evaluate ImageNet classification. '
                'Conclusion and Limitations: More regularization may help future experiments.')
    blocks = summary_blocks(original)
    assert [heading for heading, _ in blocks if heading] == [
        'Original Technical Mechanism', 'Experimental Design', 'Conclusion and Limitations'
    ]
    assert 'Shortcut connections' in blocks[1][1]
    # Presentation-only: restore headings and compare all wording/values in order.
    restored = ' '.join((heading + ': ' if heading else '') + paragraph
                        for heading, paragraph in blocks)
    assert re.sub(r'\s+', ' ', restored).strip() == original


def test_reader_retains_numbers_equations_and_source_text():
    original = ('The network learns F(x) = H(x) − x. '
                'The ImageNet model has 4.49% top-5 validation error. '
                'An ensemble reports 3.57% test error. '
                'This is a separate experiment. More work is possible.')
    paragraphs = summary_blocks(original, sentence_limit=3)
    assert len(paragraphs) == 2
    restored = ' '.join(paragraph for _, paragraph in paragraphs)
    assert restored == original


def test_page_number_field_and_previous_cosmetic_fixes_kept():
    app = (ROOT / 'research_workspace.py').read_text(encoding='utf-8')
    css = (ROOT / 'workspace_style.py').read_text(encoding='utf-8')
    assert "st.number_input('Page number'" in app
    assert "'PDF Extraction Studio'" not in app
    assert "'PDF Extraction'" in app
    assert 'ONE APPLICATION · FIVE CONNECTED FEATURES' not in app
    assert 'No paid API required. Local Ollama is used for generative features.' not in app
    assert 'PaperLens' in app
    assert 'render_identity_card(title, authors, \'Paper profile\')' in app
    assert "render_identity_card(title, authors, 'Scientific paper')" in app
    assert '.paper-textbox' in css and 'color:#f0f5ff!important' in css


def test_premium_changes_are_visual_and_old_pipeline_intact():
    app = (ROOT / 'research_workspace.py').read_text(encoding='utf-8')
    css = (ROOT / 'workspace_style.py').read_text(encoding='utf-8')
    assert 'render_reader(overview[\'summary\']' in app
    assert "render_reader(section['summary']" in app
    assert 'format_func=lambda option:' in app and 'NAV_ICONS' in app
    assert '.section-heading' in css and '.summary-reader' in css
    assert 'workspace_engines' in app
    assert 'extract_hybrid(' in app
    assert 'build_scientific_summary(' in app
    assert 'answer_with_gemini(' in app
    assert 'comparison_rows(' in app
    assert 'compare_validity(' in app


def test_bold_inline_scientific_labels_are_rendered_as_headings():
    example = ('The study addresses training difficulty. '
               '**Original Technical Mechanism:** The model learns a residual mapping. '
               '**Experimental Design**: It evaluates ImageNet classification.')
    blocks = summary_blocks(example)
    assert [heading for heading, _ in blocks] == [
        '', 'Original Technical Mechanism', 'Experimental Design'
    ]
    assert 'residual mapping' in blocks[1][1]
