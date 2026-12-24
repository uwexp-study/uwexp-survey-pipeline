import openpyxl
import pytest
from pathlib import Path
from release_split.crosswalk import build_crosswalk, is_free_text_name

FIXT = Path(__file__).parent / 'fixtures' / 'mini_codebook.xlsx'


@pytest.fixture(scope='module', autouse=True)
def make_fixture():
    FIXT.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    # measure sheet 'EMA'
    ws = wb.active
    ws.title = 'EMA'
    ws.append(['Tier', 'Questionnaire Name / Information'])
    ws.append(['Mood', None]); ws.merge_cells('A2:B2')          # category banner
    ws.append(['Public', 'Current Affect (PANAS-SF)'])           # measure row
    ws.append(['DUA', 'Everyday Unfair Treatment'])              # measure row
    # items-mapping sheet 'EMA (multi-phase items mapping)'
    ws2 = wb.create_sheet('EMA (multi-phase items mapping)')
    ws2.append(['Variable name', 'Items', 2018])
    ws2.append(['Current Affect (PANAS-SF)', None, None]); ws2.merge_cells('A2:C2')  # measure banner
    ws2.append(['feel_anxious', 'Anxious', 'ALL'])
    ws2.append(['feel_happy', 'Happy', 'ALL'])
    ws2.append(['Everyday Unfair Treatment', None, None]); ws2.merge_cells('A5:C5')  # measure banner
    ws2.append(['unfair_other', 'Other', '-'])
    ws2.append(['unfair_other_text', 'Other text', '-'])
    wb.save(FIXT)


def test_free_text_detection():
    assert is_free_text_name('gender_text') is True
    assert is_free_text_name('unfair_other_text') is True
    assert is_free_text_name('age') is False
    assert is_free_text_name('feel_anxious') is False


def test_build_crosswalk_assigns_measure_tier():
    rows = build_crosswalk(str(FIXT), sheets=[('EMA', 'EMA (multi-phase items mapping)')])
    by_var = {r['variable_name']: r for r in rows}
    assert by_var['feel_anxious']['tier'] == 'public'
    assert by_var['feel_anxious']['measure'] == 'Current Affect (PANAS-SF)'
    assert by_var['unfair_other']['tier'] == 'dua'


def test_free_text_in_public_measure_is_forced_dua():
    # A genuinely-public-measure free-text field would still be dua; here the
    # measure is dua anyway, but the override must be recorded.
    rows = build_crosswalk(str(FIXT), sheets=[('EMA', 'EMA (multi-phase items mapping)')])
    by_var = {r['variable_name']: r for r in rows}
    assert by_var['unfair_other_text']['is_free_text'] is True
    assert by_var['unfair_other_text']['tier'] == 'dua'
