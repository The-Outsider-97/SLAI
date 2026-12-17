"""Rebuild examples/shakespeare.spt: a 20-slide talk about William Shakespeare that uses most of what SPT can do.

    python -m applications.spt.examples.make_shakespeare

Facts come from the Folger, the Shakespeare Birthplace Trust-era chronologies at the Internet Shakespeare Editions, Shakespeare's Globe,
the Kennedy Center, Poets.org and History.com (listed in the speaker notes of the last slide). Everything is made with the same operations the
editor sends, so the deck opens, edits, plays and exports like any other.
"""
import uuid
from pathlib import Path

from src.utils.spt import SPTDocument
from src.utils.presentation_formats import spt_template_library as library

HERE = Path(__file__).parent


def eid():
    return str(uuid.uuid4())


class Deck:
    def __init__(self):
        self.doc = SPTDocument.from_template(library.executive_red(), "William Shakespeare: life, stage and legacy")
        self.layout = {layout["key"]: layout["id"] for layout in self.doc.layouts}
        self.slides = [self.doc.query_slides()[0]["id"]]
        self.first = True

    def slide(self, key, fills, *, notes, transition=("fade", 0.6), name=None):
        if self.first and key == "title":
            sid, self.first = self.slides[0], False
        else:
            sid = eid()
            self.doc.apply([{"op": "add_slide", "layout_id": self.layout[key], "slide_id": sid, "title": name or fills.get("title", key)}])
            self.slides.append(sid)
        self.doc.apply([{"op": "fill_placeholders", "slide_id": sid, "fills": fills},
                        {"op": "update_slide", "slide_id": sid, "updates": {"notes": notes if isinstance(notes, list) else [notes], "title": name or fills.get("title", key)}},
                        {"op": "set_transition", "slide_id": sid, "transition": {"kind": transition[0], "duration": transition[1]}}])
        return sid

    def drop(self, sid, role):
        """Remove a placeholder the slide does not use."""
        for element in self.doc.slide_details(sid)["elements"]:
            if element.get("placeholder", {}).get("role") == role:
                self.doc.apply([{"op": "remove_element", "element_id": element["id"]}])

    def text(self, sid, text, bounds, **style):
        return self.doc.add_text(sid, text, dict(zip(("x", "y", "width", "height"), bounds)), style=style)

    def shape(self, sid, kind, bounds, text=None, **style):
        ident = eid()
        self.doc.apply([{"op": "insert_shape", "slide_id": sid, "element_id": ident, "kind": kind, "text": text,
                         "bounds": dict(zip(("x", "y", "width", "height"), bounds)), "style": style}])
        return ident

    def chart(self, sid, kind, grid, bounds, **options):
        ident = eid()
        self.doc.apply([{"op": "insert_chart", "slide_id": sid, "element_id": ident, "chart_type": kind, "grid": grid,
                         "bounds": dict(zip(("x", "y", "width", "height"), bounds)), **options}])
        return ident

    def diagram(self, sid, layout, outline, bounds, links=""):
        ident = eid()
        self.doc.apply([{"op": "insert_diagram", "slide_id": sid, "element_id": ident, "layout": layout, "outline": outline, "links": links,
                         "bounds": dict(zip(("x", "y", "width", "height"), bounds))}])
        return ident

    def effect(self, sid, element, effect, trigger="on-click", duration=0.6, delay=0):
        self.doc.apply([{"op": "add_effect", "slide_id": sid, "element_id": element, "effect": effect, "trigger": trigger, "duration": duration, "delay": delay}])

    def bullets(self, element, lines, size=None, marker=True):
        run = {"font_size": size} if size else {}
        look = {"list": {"kind": "bullet", "marker": "•"}, "space_after": 12} if marker else {"space_after": 12}
        paragraphs = [{"runs": [{"text": line, "style": run}], "style": look} for line in lines]
        self.doc.apply([{"op": "set_rich_text", "element_id": element, "paragraphs": paragraphs}])

    def body(self, sid, lines, size=None, marker=True):
        for element in self.doc.slide_details(sid)["elements"]:
            if element.get("placeholder", {}).get("role") == "body":
                self.bullets(element["id"], lines, size, marker)
                return element["id"]


def build():
    d = Deck()
    doc = d.doc

    # 1 ----------------------------------------------------------------------------------------------------------------- title
    s = d.slide("title", {"title": "William Shakespeare", "subtitle": "Life, stage and legacy of the Bard of Avon", "author": "A tour in twenty slides", "date": "1564 – 1616"},
                notes="Welcome. Twenty slides: the man, the theatre, the works and what lasted. Press Space or click to move through the animations.", transition=("fade", 1.0), name="Title")

    # 2 ------------------------------------------------------------------------------------------------------------------ plan
    s = d.slide("content", {"title": "The plan"}, notes="Four parts, each with a divider slide: Life, The stage, The works, Legacy.", name="The plan")
    d.drop(s, "body")
    d.diagram(s, "hierarchy", "Shakespeare\n  Life\n    Stratford\n    London\n  The stage\n    The Globe\n    The King's Men\n  The works\n    Plays\n    Sonnets\n  Legacy\n    First Folio\n    Language",
              (60, 130, 840, 370))

    # 3 ----------------------------------------------------------------------------------------------------------- section: life
    d.slide("section", {"title": "Life", "subtitle": "Stratford, London and back again"}, notes="Part one.", transition=("split", 0.8), name="Part 1: Life")

    # 4 ------------------------------------------------------------------------------------------------------------ life timeline
    s = d.slide("content", {"title": "A life in six dates"}, name="A life in six dates",
                notes="Baptised 26 April 1564 at Holy Trinity, Stratford. Married Anne Hathaway in 1582, aged 18. Partner in the Lord Chamberlain's Men by 1594. The Globe opened in 1599. The company became the King's Men in 1603. Died 23 April 1616.")
    d.drop(s, "body")
    d.diagram(s, "timeline", "1564\nBaptised in Stratford\n1582\nMarries Anne Hathaway\n1594\nJoins the Lord Chamberlain's Men\n1599\nThe Globe opens\n1603\nBecomes the King's Men\n1616\nDies, aged 52"
              .replace("1564\nBaptised in Stratford", "1564 · Baptised in Stratford").replace("1582\nMarries Anne Hathaway", "1582 · Marries Anne Hathaway")
              .replace("1594\nJoins the Lord Chamberlain's Men", "1594 · Joins the Lord Chamberlain's Men").replace("1599\nThe Globe opens", "1599 · The Globe opens")
              .replace("1603\nBecomes the King's Men", "1603 · Becomes the King's Men").replace("1616\nDies, aged 52", "1616 · Dies, aged 52"), (40, 140, 880, 330))

    # 5 ----------------------------------------------------------------------------------------------------------------- family
    s = d.slide("content", {"title": "The Shakespeare household"}, name="The household",
                notes="He was the third of eight children of John and Mary Shakespeare. Susanna was baptised on 26 May 1583, the twins Hamnet and Judith on 2 February 1585. Hamnet, the only son, died at eleven.")
    d.drop(s, "body")
    table = eid()
    doc.apply([{"op": "insert_table", "slide_id": s, "element_id": table, "bounds": {"x": 60, "y": 130, "width": 840, "height": 290}, "rows": 6, "columns": 3, "table_style": "banded"},
               {"op": "edit_table", "element_id": table, "action": "from_text",
                "text": "Wife, son and daughters\t\t\nPerson\tRelation\tRecord\nAnne Hathaway\tWife\tMarried November 1582\nSusanna\tDaughter\tBaptised 26 May 1583\nHamnet\tSon, twin\tBaptised 2 February 1585; died 1596\nJudith\tDaughter, twin\tBaptised 2 February 1585"},
               {"op": "edit_table", "element_id": table, "action": "merge", "range": [0, 0, 0, 2]},
               {"op": "edit_table", "element_id": table, "action": "set_style", "header_rows": 2, "font_size": 20},
               {"op": "edit_table", "element_id": table, "action": "format", "range": [0, 0, 0, 2], "style": {"align": "center", "bold": True}},
               {"op": "edit_table", "element_id": table, "action": "resize", "col_widths": [250, 220, 370]}])
    d.text(s, "Shakespeare was the third of eight children born to John and Mary Shakespeare.", (60, 440, 840, 40), font_size=18, color="@muted")

    # 6 ---------------------------------------------------------------------------------------------------- two dates, one connector
    s = d.slide("content", {"title": "Baptised in April, died in April"}, name="Two dates",
                notes="His birthday is unrecorded. Tradition says 23 April, St George's Day, which is also the day he died in 1616. The star travels along the line: click once.")
    d.drop(s, "body")
    left = d.shape(s, "rounded-rectangle", (60, 170, 260, 110), "Baptised\n26 April 1564", fill="@accent2", color="#FFFFFF", font_size=26)
    middle = d.shape(s, "ellipse", (390, 160, 180, 130), "52 years", fill="@surface", stroke="@accent1", stroke_width=3, font_size=26)
    right = d.shape(s, "rounded-rectangle", (640, 170, 260, 110), "Died\n23 April 1616", fill="@dark", color="#FFFFFF", font_size=26)
    for a, b, a1, a2 in ((left, middle, "right", "left"), (middle, right, "right", "left")):
        doc.apply([{"op": "insert_connector", "slide_id": s, "element_id": eid(), "start": {"element_id": a, "anchor": a1}, "end": {"element_id": b, "anchor": a2}, "route": "straight"}])
    star = d.shape(s, "star", (170, 300, 40, 40), fill="@accent1", stroke="none")
    doc.apply([{"op": "set_motion_path", "slide_id": s, "element_id": star, "points": [{"x": 380, "y": 0, "duration": 1.4}, {"x": 700, "y": 0, "duration": 1.4}], "smooth": True}])
    d.text(s, "His birthday was never recorded. Tradition gives 23 April, St George's Day: the day he died.", (60, 380, 840, 80), font_size=24, align="center")

    # 7 ------------------------------------------------------------------------------------------------------- section: the stage
    d.slide("section", {"title": "The stage", "subtitle": "Playwright, actor and shareholder"}, notes="Part two.", transition=("split", 0.8), name="Part 2: The stage")

    # 8 -------------------------------------------------------------------------------------------------------------------- Globe
    s = d.slide("content", {"title": "From The Theatre to the Globe"}, name="The Globe",
                notes="The Burbages took down The Theatre in Shoreditch in 1599 after a lease dispute and used its timbers to build the Globe on Bankside. The Globe burned in June 1613 and was rebuilt with a tile roof. A working replica opened on Bankside in 1997.")
    d.drop(s, "body")
    d.diagram(s, "process", "The Theatre, Shoreditch\nTaken down, 1599\nThe Globe, Bankside\nFire, June 1613\nRebuilt with a tile roof", (40, 150, 880, 190))
    d.text(s, "A working replica of the Globe opened on Bankside in 1997.", (60, 400, 840, 50), font_size=22, align="center", color="@muted")

    # 9 ----------------------------------------------------------------------------------------------------------------- three jobs
    s = d.slide("content", {"title": "Three jobs in one company"}, name="Three jobs",
                notes="From 1594 he was a partner in the Lord Chamberlain's Men, as actor and main playwright. The company became the King's Men in 1603 when James I took the throne. His last recorded acting job was in Ben Jonson's Sejanus, 1603.")
    d.drop(s, "body")
    core = d.shape(s, "ellipse", (60, 250, 200, 110), "Shakespeare", fill="@accent1", color="#FFFFFF", font_size=24, stroke="none")
    jobs = [d.shape(s, "rounded-rectangle", (380, y, 240, 70), label, fill="@surface", stroke="@accent2", stroke_width=2, font_size=22)
            for y, label in ((140, "Playwright"), (275, "Actor"), (410, "Shareholder"))]
    for job, route in zip(jobs, ("curved", "straight", "curved")):
        doc.apply([{"op": "insert_connector", "slide_id": s, "element_id": eid(), "start": {"element_id": core, "anchor": "right"}, "end": {"element_id": job, "anchor": "left"}, "route": route}])
    note = d.text(s, "Lord Chamberlain's Men, 1594.\nThe King's Men, from 1603.", (680, 250, 240, 110), font_size=20, color="@muted")
    for job in jobs:
        d.effect(s, job, "fly-in-right", trigger="after-previous", duration=0.5)
    d.effect(s, note, "fade-in", trigger="after-previous", duration=0.6)

    # 10 ------------------------------------------------------------------------------------------------------- section: the works
    d.slide("section", {"title": "The works", "subtitle": "Plays, poems and what the Folio saved"}, notes="Part three.", transition=("split", 0.8), name="Part 3: The works")

    # 11 ---------------------------------------------------------------------------------------------------------------- First Folio
    s = d.slide("content", {"title": "The First Folio, 1623"}, name="The First Folio",
                notes="John Heminges and Henry Condell, fellow actors in his company, collected 36 plays seven years after his death: 14 comedies, 10 histories and 12 tragedies. Eighteen had never been printed before, among them Macbeth, The Tempest and Twelfth Night. Pericles, The Two Noble Kinsmen and Edward III are generally accepted as co-written but are not in it.")
    d.drop(s, "body")
    ch = d.chart(s, "donut", [["", "Plays"], ["Comedies", "14"], ["Histories", "10"], ["Tragedies", "12"]], (50, 130, 470, 370), title="36 plays in three kinds", labels=True)
    t = d.text(s, "", (550, 150, 350, 330), font_size=22)
    d.bullets(t, ["Collected by two of his fellow actors, John Heminges and Henry Condell.", "Printed seven years after his death.", "Eighteen plays appeared in print for the first time, among them Macbeth and The Tempest."], size=22)

    # 12 ---------------------------------------------------------------------------------------------------------------- key works
    s = d.slide("content", {"title": "What he wrote, and when"}, name="Key works by period",
                notes="Dates of the plays are approximate: scholars work them out from records, references and style. Source: the Internet Shakespeare Editions chronology.")
    d.drop(s, "body")
    table = eid()
    doc.apply([{"op": "insert_table", "slide_id": s, "element_id": table, "bounds": {"x": 60, "y": 130, "width": 840, "height": 300}, "rows": 6, "columns": 2, "table_style": "grid"},
               {"op": "edit_table", "element_id": table, "action": "from_text",
                "text": "Years\tPlays\n1594–95\tA Midsummer Night's Dream, Richard II, Romeo and Juliet\n1596–98\tThe Merchant of Venice, Henry IV (Parts 1 and 2)\n1599\tAs You Like It, Henry V, Julius Caesar\n1600–02\tTwelfth Night, Hamlet, Troilus and Cressida, All's Well That Ends Well\n1603–04\tMeasure for Measure, Othello"},
               {"op": "edit_table", "element_id": table, "action": "set_style", "header_rows": 1, "header_cols": 1, "font_size": 20},
               {"op": "edit_table", "element_id": table, "action": "resize", "col_widths": [170, 670]}])
    d.text(s, "Dates are approximate.", (60, 450, 840, 36), font_size=16, color="@muted")

    # 13 ------------------------------------------------------------------------------------------------------------------ sonnets
    s = d.slide("content", {"title": "154 sonnets"}, name="The sonnets",
                notes="Published in 1609 though written mostly between 1593 and 1601. Sonnets 1 to 126 address a beloved young man, 127 to 152 a 'Dark Lady', and the last two stand apart. Each has three quatrains and a couplet.")
    d.drop(s, "body")
    d.chart(s, "pie", [["", "Sonnets"], ["To a young man (1–126)", "126"], ["To the Dark Lady (127–152)", "26"], ["The last two (153–154)", "2"]], (50, 130, 520, 370), title="Who the sonnets speak to", labels=True)
    t = d.text(s, "", (600, 160, 310, 300), font_size=22)
    d.bullets(t, ["Published in 1609.", "Written mostly between 1593 and 1601.", "Three quatrains and a couplet."], size=22)

    # 14 ------------------------------------------------------------------------------------------------------- age at milestones
    s = d.slide("content", {"title": "How old he was"}, name="Age at milestones",
                notes="Age is the year minus 1564, so it is approximate to within a year. He retired to Stratford about three years before his death.")
    d.drop(s, "body")
    d.chart(s, "column", [["", "Age"], ["Marries, 1582", "18"], ["Chamberlain's Men, 1594", "30"], ["Globe opens, 1599", "35"], ["King's Men, 1603", "39"], ["Back in Stratford, c.1613", "49"], ["Dies, 1616", "52"]],
            (60, 130, 840, 340), title="Age at each milestone (years, approximate)", labels=True)

    # 15 -------------------------------------------------------------------------------------------------------------------- words
    s = d.slide("content", {"title": "Words he made everyday"}, name="Words",
                notes="Not every word here is a proven coinage, but his plays brought each into wide use. Click: the words appear as they are typed.")
    body = d.body(s, ["bubble · elbow · swagger · lonely", "amazement · dwindle · watchdog · unaware"], size=34, marker=False)
    doc.apply([{"op": "update_element", "element_id": body, "updates": {"bounds": {"x": 60, "y": 150, "width": 840, "height": 130}, "style": {"font_size": 34}}}])
    d.effect(s, body, "type-words", trigger="on-click", duration=3.0)
    d.shape(s, "cloud", (330, 320, 300, 150), "thousands of words", fill="@surface", stroke="@accent1", stroke_width=3, font_size=22)

    # 16 --------------------------------------------------------------------------------------------------------------------- lines
    s = d.slide("content", {"title": "Lines you already know"}, name="Famous lines",
                notes="Click to bring in one line at a time: Hamlet, As You Like It, A Midsummer Night's Dream and Macbeth.")
    d.drop(s, "body")
    quotes = [("To be, or not to be", "Hamlet"), ("All the world's a stage", "As You Like It"),
              ("The course of true love never did run smooth", "A Midsummer Night's Dream"), ("Double, double toil and trouble", "Macbeth")]
    for i, (line, play) in enumerate(quotes):
        x, y = 60 + (i % 2) * 430, 130 + (i // 2) * 190
        bubble = d.shape(s, "speech-bubble", (x, y, 410, 170), f"“{line}”\n{play}", fill="@surface", stroke="@accent2", stroke_width=2, font_size=22)
        d.effect(s, bubble, "zoom-in", trigger="on-click", duration=0.5)

    # 17 ----------------------------------------------------------------------------------------------------------- section: legacy
    d.slide("section", {"title": "Legacy", "subtitle": "Print, stage and language"}, notes="Part four.", transition=("split", 0.8), name="Part 4: Legacy")

    # 18 ----------------------------------------------------------------------------------------------------------- print timeline
    s = d.slide("content", {"title": "How his words reached print"}, name="Print history",
                notes="About half the plays were printed in his lifetime as single editions called quartos. The rest waited for the Folio. His first publication, in 1593, was the poem Venus and Adonis.")
    d.drop(s, "body")
    d.diagram(s, "timeline", "1593 · First publication, the poem Venus and Adonis\n1609 · The Sonnets are printed\n1616 · He dies\n1623 · The First Folio", (60, 150, 840, 250))
    d.text(s, "About half his plays were printed in his lifetime as single editions called quartos.", (60, 420, 840, 60), font_size=20, align="center", color="@muted")

    # 19 --------------------------------------------------------------------------------------------------------------------- summary
    s = d.slide("summary", {"title": "Why he still matters"}, name="Why he still matters",
                notes="Four things to take away.")
    d.body(s, ["Thirty-six plays were saved in one book in 1623.", "Tragedy, comedy and history: the three kinds the Folio gave us.", "Thousands of words and phrases entered English through his work.",
               "His plays are still staged at a rebuilt Globe on the Bankside."], size=28)

    # 20 ----------------------------------------------------------------------------------------------------------------------- end
    d.slide("closing", {"title": "Thank you", "subtitle": "The rest is silence.", "author": "Hamlet, Act 5"},
            notes=["Sources: Folger Shakespeare Library; Internet Shakespeare Editions chronology; Shakespeare's Globe; the Kennedy Center; Poets.org; History.com; Dictionary.com on words.", "Dates of the plays are scholars' estimates."], transition=("fade", 1.0), name="Thank you")

    # sections --------------------------------------------------------------------------------------------------------------------
    ids = d.slides
    for name, a, b in (("Opening", 0, 2), ("Life", 2, 6), ("The stage", 6, 9), ("The works", 9, 16), ("Legacy", 16, 20)):
        doc.apply([{"op": "add_section", "name": name, "slide_ids": ids[a:b]}])
    return doc


if __name__ == "__main__":
    deck = build()
    (HERE / "shakespeare.spt").write_bytes(deck.dumps())
    print("slides:", len(deck.query_slides()))
