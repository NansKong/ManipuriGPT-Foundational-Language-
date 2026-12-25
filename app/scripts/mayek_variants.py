"""English variants for the expanded Mayek-only experiment."""
from app.scripts.build_native_sft import APPROVED, read_rows
from app.sft.splits import canonical

# Two new English inputs per target. Keep original Mayek spellings and registers.
VARIANTS = """
N001|Could I have some water, please?|Some water for me, please.
N002|I'm heading home.|I am on my way home.
N003|What are you called?|What do people call you?
N004|It's raining today.|Today it's raining.
N005|I don't get it.|I can't understand.
N006|Please take a seat here.|Sit here, please.
N009|Where can I find my book?|Where is my book located?
N010|I own two books.|I've got a pair of books.
N011|We are meeting tomorrow.|Tomorrow we'll meet.
N012|The shop isn't open today.|Today the shop isn't open.
N013|I did not go yesterday.|Yesterday I didn't go.
N014|Who was it that brought this bag?|Who brought this bag here?
N015|Write your name here, please.|Please put your name down here.
N016|Which bus should I take to Imphal?|Which bus is bound for Imphal?
N017/forms|When does the bus depart?|At what time does the bus leave?
N017/replies|It departs at ten.|It leaves at ten o'clock.
N018|I do not know the time.|I don't know what time it is.
N019/forms|What does this book cost?|What's the price of this book?
N019/replies|It's seventy rupees.|It costs 70 rupees.
N020|Which book are you referring to?|What book do you mean?
TR01|My little brother has already eaten.|My younger brother has had his meal already.
TR02|Before you leave, please switch off the light.|Please turn the light off before you go.
TR03|I forgot to bring the umbrella along.|I forgot to take the umbrella with me.
TR04|Until the door opened, we waited outside.|We stayed outside waiting for the door to open.
TR05|She went to the market but bought nothing.|Although she went to the market, she didn't buy a thing.
TR06|Could you say that a bit more slowly?|Can you say that at a slower pace?
TR07|Place the phone on the table by the window.|Put the phone on the table next to the window.
TR08|I called two times, but nobody answered.|No one picked up either of my two calls.
TR09|Everyone was asleep when I got home.|When I arrived home, everyone was sleeping.
TR10|Before you eat, wash your hands.|Wash your hands before eating.
TR11|Is it safe to walk along this road at night?|At night, is this road safe to walk on?
TR12|The power came back a short while ago.|A little while ago, the electricity came back on.
sft_tran_94838625|Saahil Prem and Amrit Maghera play the lead roles in the film.|The lead roles in the film are played by Saahil Prem and Amrit Maghera.
CV01/question|May I borrow a pen?|Could I borrow a pen?
CV01/reply|Yes, you may take this one.|Sure, you can take this one.
CV02/question|Did you see my key?|Have you seen my key anywhere?
CV02/reply|I have not seen it.|I haven't seen that.
CV03/question|Is any drinking water left?|Is there still any water to drink?
CV03/reply|There's none left.|There is nothing left.
CV04/question|Would you prefer tea or water?|Which would you like, tea or water?
CV04/reply|I'll have water, please.|I'd like water, please.
CV05/question|Which door do I go through?|Which door should I go through?
CV05/reply|Go through the back door.|Use the door at the back.
CV06/question|Is my order ready yet?|Is my order all set?
CV06/reply|Could you please tell me your name?|May I ask your name?
CV07/question|Where did you place my bag?|Where have you put my bag?
CV07/reply|It is under the chair.|It's beneath the chair.
CV08/question|Can I buy a single piece?|May I buy just one piece?
CV08/reply|We sell it only by the packet.|We only sell it in packets.
"""


def expand(train, held, dialogues):
    film, = [r for r in read_rows(APPROVED) if r["id"] == "sft_tran_94838625" and r["split"] == "train"]
    rows = list(train)

    def add(key, en, mm, evidence):
        rows.append(dict(train[0], id=key+"/en_to_mm", source=key, input=en, output=mm, evidence=evidence))

    add(film["id"], film["forms"]["en"], film["forms"]["mni-Mtei"], film["evidence"])
    for r in dialogues:
        if r["script"] == "mni-Mtei" and r["task_type"] == "conversation":
            q, a = map(str.strip, r["english_gloss"].split("→"))
            add(r["source"]+"/question", q, r["input"], r["evidence"])
            add(r["source"]+"/reply", a, r["output"], r["evidence"])
    if len(rows) != 49:
        raise ValueError("Expected 49 source pairs")
    for row, line in zip(rows[:], VARIANTS.strip().splitlines(), strict=True):
        key, *variants = line.split("|")
        if not row["id"].startswith(key+"/") or len(variants) != 2:
            raise ValueError(row["id"])
        for i, variant in enumerate(variants, 1):
            rows.append(dict(row, id=f"{row['id']}/variant{i}", input=variant,
                             evidence=row["evidence"]+" / generated English rephrasing"))
    prompts = {canonical(r["input"]) for r in rows}
    if len(prompts) != len(rows) or prompts.intersection(canonical(r["input"]) for r in held):
        raise ValueError("Duplicate or held-out input")
    return rows

