import json

from carbenv.localize import build, check
from carbenv.server.carb_environment import load_tasks


def test_new_language_checks():
    source = "Breakfast: 1 cup of milk, 2 g of sugar."
    assert check(source, "সকালের খাবার: 1 কাপ দুধ, 2 গ্রাম চিনি।", "bn-Beng-IN") == "kept"
    assert check(source, "সকালের খাবার: 1 বাটি দুধ, 2 গ্রাম চিনি।", "bn-Beng-IN") == "unit changed"  # cup became bowl
    assert check(source, "సకాలం: 1 కప్ పాలు, 3 గ్రా చక్కెర.", "te-Telu-IN") == "numbers changed"
    assert check(source, "Breakfast: 1 cup milk, 2 g sugar.", "pa-Guru-IN") == "wrong script"


def test_build_writes_only_locales_in_the_file(tmp_path):
    task = load_tasks("core")[0]
    rows = [{"translation_join_id": 1, "target_language_code": "original", "original_prompt": task["description"]},
            {"translation_join_id": 1, "target_language_code": "bn-Beng-IN", "original_prompt": task["description"],
             "enhanced_prompt": task["description"]}]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out, _ = build(str(path), "core")
    assert set(out) == {"bn-Beng-IN"}  # never hi/ta/enin, so earlier frozen files are not overwritten


def test_food_swap_is_dropped():
    source = "Lunch: 140 g of ham sandwich on white, with cheese."
    assert check(source, "दोपहर का भोजन: 140 ग्राम पनीर वाला हैम सैंडविच।", "hi-Deva-IN") == "food swapped"
    assert check("Lunch: 140 g of paneer.", "दोपहर का भोजन: 140 ग्राम पनीर।", "hi-Deva-IN") == "kept"
    assert check("Snack: 1 slice of bread.", "নাস্তা: 1 টুকরো রুটি।", "bn-Beng-IN") == "kept"  # ruti is Bengali for bread
