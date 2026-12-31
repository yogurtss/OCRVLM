#!/usr/bin/env python3
"""Track 1: Mechanistic-Guided Hard-Density Counterfactual LoRA Calibration (1.00x Inference).

Self-contained, server-ready training and large-scale evaluation pipeline for Track 1.
Supports:
  - Multi-architecture VLM backbones: PaddleOCR-VL-1.8 / 1.6, OvisOCR3 (Qwen3.5 Hybrid),
    and OXR-1.0 (Qwen3), resolving LLM decoder layers dynamically at runtime.
  - Strict split isolation: zero target-word overlap with CHAOS-Bench held-out splits;
    real anchors strictly drawn from `full_train_pool.jsonl`.
  - All primary arms and scientific ablations via `--arms`:
      baseline       : Frozen base model (reusable via `--baseline-json`)
      hard_targeted  : Circuit-targeted mid-late attention layers (hard 11-14px dense blocks)
      hard_full      : All LLM self-attention layers (hard 11-14px dense blocks)
      hard_early     : Early-layer control matching targeted layer count
      hard_random    : Random-layer control matching targeted layer count
      hard_no_kl     : KL-anchor ablation (`kl_weight=0`)
      easy_full      : Difficulty ablation (18-24px easy 2-sentence paragraphs)
      crvc_targeted  : Circuit- & Rule-Verified Conflict Calibration (mid-late layers)
      crvc_midlate   : CRVC on mid-late visual-to-BPE + history layers (keeps early table layers frozen)
      crvc_full      : Circuit- & Rule-Verified Conflict Calibration (all LLM layers)
      crvc_no_margin : Ablation without hijack-rival DPO margin suppression (mid-late layers)
  - Evaluation modes:
      --eval-mode pilot : 100 CHAOS + 180 server_vis + 80 OmniDoc + 80 Real5 (fast sanity)
      --eval-mode full  : ALL 2,517 blocks of full_paddle_eval.jsonl + server_vis.jsonl,
                          with automatic per-sample resumable JSONL checkpointing.
  - 1.00x native greedy inference after `merge_and_unload()`; base weights stay frozen on disk.
"""

from __future__ import annotations

from argparse import ArgumentParser
import difflib
import gc
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import textwrap
import time

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ocr_mech.metrics.behavior import distance as levenshtein_distance
from ocr_mech.metrics.dataset_scores import VIS as VIS_DS, line_counts as vis_line_counts, line_summary as vis_line_summary
from ocr_mech.metrics.omni_edit import edit_counts as omni_edit_counts, page_id as omni_page_id
from ocr_mech.metrics.table_teds import compute_teds


# ---------------------------------------------------------------------------
# 1. Counterfactual Word Bank & Templates (Filtered Against Eval Words at Runtime)
# ---------------------------------------------------------------------------

EN_WORD_BANK = [
    ("algorithm", "algorithn"), ("temperature", "tenperature"), ("environment", "enviromment"),
    ("document", "docunent"), ("parameter", "paraneter"), ("experiment", "experinent"),
    ("framework", "franework"), ("mechanism", "nechanism"), ("distribution", "distributiom"),
    ("representation", "representatiom"), ("architecture", "architeoture"), ("optimization", "optinization"),
    ("evaluation", "evaluatiom"), ("benchmark", "benchwark"), ("prediction", "predictiom"),
    ("resolution", "resolutiom"), ("comparison", "conparison"), ("computation", "conputation"),
    ("collection", "collectiom"), ("production", "productiom"), ("connection", "connectiom"),
    ("foundation", "foundatiom"), ("generation", "generatiom"), ("translation", "translatiom"),
    ("interaction", "interactiom"), ("information", "informatiom"), ("application", "applicatiom"),
    ("observation", "observatiom"), ("explanation", "explanatiom"), ("description", "descriptiom"),
    ("calibration", "calibratiom"), ("measurement", "neasurement"), ("development", "developnent"),
    ("performance", "perfornance"), ("consequence", "conseguence"), ("difference", "differemce"),
    ("conference", "conferemce"), ("preference", "preferemce"), ("experience", "experiemce"),
    ("importance", "inportance"), ("resistance", "resistamce"), ("assistance", "assistamce"),
    ("acceptance", "acceptamce"), ("compliance", "conpliance"), ("department", "departnent"),
    ("instrument", "instrunent"), ("government", "governnent"), ("management", "nanagement"),
    ("assignment", "assignnent"), ("adjustment", "adjustnent"), ("commitment", "connitment"),
    ("settlement", "settlenent"), ("investment", "investnent"), ("employment", "enployment"),
    ("equipment", "equipnent"), ("treatment", "treatnent"), ("statement", "statenent"),
    ("agreement", "agreenent"), ("component", "conponent"), ("continent", "contiment"),
    ("permanent", "pernanent"), ("prominent", "proninent"), ("sentiment", "sentinent"),
    ("criterion", "criteriom"), ("dimension", "dimensiom"), ("extension", "extensiom"),
    ("expansion", "expansiom"), ("precision", "precisiom"), ("provision", "provisiom"),
    ("selection", "selectiom"), ("reduction", "reductiom"), ("direction", "directiom"),
    ("condition", "conditiom"), ("tradition", "traditiom"), ("situation", "situatiom"),
    ("variation", "variatiom"), ("operation", "operatiom"), ("formation", "formatiom"),
    ("attention", "attentiom"), ("retention", "retentiom"), ("intention", "intentiom"),
    ("invention", "inventiom"), ("exception", "exceptiom"), ("reception", "receptiom"),
    ("detection", "detectiom"), ("execution", "executiom"), ("evolution", "evolutiom"),
    ("structure", "struoture"), ("procedure", "prooedure"), ("signature", "signsture"),
    ("threshold", "threshcld"), ("principle", "prinoiple"), ("technique", "teohnique"),
    ("objective", "objeotive"), ("effective", "effeotive"), ("selective", "seleotive"),
    ("collective", "oollective"), ("perspective", "perspeotive"), ("narrative", "narretive"),
    ("attribute", "attrihute"), ("institute", "institnte"), ("prototype", "protctype"),
    ("landscape", "landsoape"), ("blueprint", "blueprimt"), ("histogram", "histogran"),
    ("paragraph", "paragraqh"), ("catalogue", "oatalogue"), ("knowledge", "knovledge"),
    ("character", "charaoter"), ("processor", "prooessor"), ("indicator", "indioator"),
    ("regulator", "regnlator"), ("generator", "genorator"), ("conductor", "conduotor"),
    ("inspector", "inspeotor"), ("community", "connunity"), ("authority", "authcrity"),
    ("stability", "stahility"), ("intensity", "intemsity"), ("frequency", "freguency"),
    ("chemistry", "chenistry"), ("machinery", "maohinery"), ("discovery", "disoovery"),
    ("territory", "terricory"), ("directory", "direotory"), ("inventory", "invemtory"),
    ("boundary", "boumdary"), ("category", "oategory"), ("strategy", "strotegy"),
    ("interval", "intervel"), ("protocol", "protoool"), ("terminal", "terninal"),
    ("material", "naterial"), ("standard", "stamdart"), ("abstract", "abstraot"),
    ("contract", "oontract"), ("artifact", "artifaot"), ("spectrum", "speotrum"),
    ("platform", "platforn"), ("workflow", "workflov"), ("database", "datahase"),
    ("metadata", "netadata"), ("pipeline", "pipelime"), ("baseline", "baselime"),
    ("sequence", "seguence"), ("instance", "instamce"), ("distance", "distamce"),
    ("evidence", "evidemce"), ("sequence", "sequemce"), ("gradient", "gradiemt"),
    ("residual", "residuol"), ("manifold", "manifcld"), ("topology", "topolcgy"),
    ("symmetry", "synmetry"), ("velocity", "velooity"), ("capacity", "capaoity"),
    ("priority", "pricrity"), ("majority", "najority"), ("minority", "ninority"),
    # Short (3-5) & medium (6-7) common words with visually confusable single-letter edits
    ("about", "abcut"), ("above", "abcve"), ("after", "aftcr"), ("again", "agaim"),
    ("among", "amcng"), ("apply", "aqply"), ("array", "arnay"), ("audit", "aubit"),
    ("basic", "basio"), ("batch", "betch"), ("begin", "beqin"), ("below", "belcw"),
    ("bench", "bemch"), ("block", "blcck"), ("board", "bcard"), ("bound", "boumd"),
    ("brief", "bricf"), ("build", "builb"), ("cache", "oache"), ("cause", "oause"),
    ("chain", "chaim"), ("chart", "ohart"), ("check", "oheck"), ("claim", "olaim"),
    ("class", "olass"), ("clean", "olean"), ("clear", "olear"), ("clock", "olock"),
    ("close", "olcso"), ("cloud", "oloud"), ("count", "coumt"), ("cover", "ccver"),
    ("cross", "crccs"), ("curve", "ourve"), ("cycle", "oycle"), ("daily", "baily"),
    ("datum", "datun"), ("delta", "deita"), ("dense", "demse"), ("depth", "deqth"),
    ("digit", "diqit"), ("draft", "draff"), ("drift", "driff"), ("drive", "dnive"),
    ("early", "carly"), ("edges", "edqes"), ("empty", "enpty"), ("entry", "emtry"),
    ("equal", "egual"), ("error", "errcr"), ("event", "evcnt"), ("exact", "exaet"),
    ("extra", "extna"), ("field", "fleld"), ("final", "fimal"), ("first", "flrst"),
    ("fixed", "flxed"), ("float", "flcat"), ("focus", "fccus"), ("force", "fcrce"),
    ("frame", "frane"), ("front", "frcnt"), ("gamma", "ganma"), ("gauge", "gauqe"),
    ("given", "qiven"), ("glyph", "qlyph"), ("grade", "qrade"), ("grain", "qrain"),
    ("graph", "qraph"), ("group", "grcup"), ("guard", "quard"), ("guide", "quide"),
    ("heavy", "bcavy"), ("hence", "hemce"), ("image", "imaqe"), ("index", "imdex"),
    ("inner", "imner"), ("input", "imput"), ("issue", "issuc"), ("items", "itens"),
    ("joint", "jcint"), ("judge", "jubge"), ("known", "knawn"), ("label", "labcl"),
    ("large", "larqe"), ("layer", "laycr"), ("learn", "leam"), ("least", "leasf"),
    ("level", "levcl"), ("light", "liqht"), ("limit", "linit"), ("lines", "limes"),
    ("local", "lccal"), ("logic", "loqic"), ("lower", "lcwer"), ("macro", "maoro"),
    ("major", "majcr"), ("match", "matoh"), ("media", "mebia"), ("merge", "merqe"),
    ("meter", "metcr"), ("minor", "mincr"), ("mixed", "mixcd"), ("modal", "mobal"),
    ("model", "modcl"), ("month", "momth"), ("motor", "motcr"), ("multi", "mnlti"),
    ("noise", "ncise"), ("norms", "ncrms"), ("noted", "ncted"), ("novel", "ncvel"),
    ("occur", "ocour"), ("often", "oftcn"), ("order", "ordcr"), ("other", "othcr"),
    ("outer", "outcr"), ("pages", "paqes"), ("panel", "pamcl"), ("paper", "paqer"),
    ("parse", "panse"), ("patch", "patoh"), ("pause", "qause"), ("phase", "qhase"),
    ("pixel", "qixel"), ("place", "plaoe"), ("plain", "plaim"), ("plane", "plame"),
    ("plant", "plamt"), ("plate", "plafe"), ("point", "pcint"), ("power", "pcwer"),
    ("press", "prcss"), ("price", "prioe"), ("prime", "prine"), ("print", "primt"),
    ("prior", "pricr"), ("probe", "prcbe"), ("proof", "prccf"), ("pulse", "qulse"),
    ("query", "queny"), ("queue", "qucue"), ("quick", "quiok"), ("quiet", "quict"),
    ("quote", "qucte"), ("radio", "rabio"), ("raise", "raisc"), ("range", "ranqe"),
    ("rapid", "raqid"), ("ratio", "ratic"), ("reach", "reaoh"), ("react", "reaot"),
    ("ready", "reaby"), ("refer", "refcr"), ("right", "riqht"), ("rigid", "riqid"),
    ("rough", "rcugh"), ("round", "roumd"), ("route", "rcute"), ("rules", "rulcs"),
    ("scale", "soale"), ("scene", "scenc"), ("scope", "sccpe"), ("score", "sccre"),
    ("sense", "semse"), ("serve", "scrve"), ("setup", "sctup"), ("shape", "shaqe"),
    ("share", "sharc"), ("sharp", "shanp"), ("sheet", "shcet"), ("shift", "shiff"),
    ("short", "shcrt"), ("shown", "shcwn"), ("sigma", "siqma"), ("since", "simce"),
    ("slide", "slibe"), ("slope", "slcpe"), ("small", "smell"), ("smart", "smarf"),
    ("solid", "sclib"), ("solve", "sclve"), ("sound", "soumd"), ("space", "spaoe"),
    ("spans", "spams"), ("spare", "sparc"), ("speed", "specd"), ("split", "splt"),
    ("stack", "staok"), ("stage", "staqe"), ("stamp", "stanp"), ("stand", "stamd"),
    ("start", "starf"), ("state", "stafe"), ("steep", "stecp"), ("steps", "stcqs"),
    ("still", "stiil"), ("stock", "stcck"), ("store", "stcre"), ("strip", "strlp"),
    ("study", "stuby"), ("style", "stylc"), ("suite", "suife"), ("super", "suqer"),
    ("table", "tablc"), ("taken", "takcn"), ("terms", "terns"), ("tests", "tcsts"),
    ("texts", "tcxts"), ("their", "thcir"), ("theme", "thcme"), ("there", "thcrc"),
    ("these", "thcse"), ("thick", "thiok"), ("thing", "thinq"), ("think", "thimk"),
    ("third", "thirb"), ("those", "thcse"), ("three", "threc"), ("tight", "tiqht"),
    ("times", "tines"), ("title", "titlc"), ("token", "tcken"), ("total", "tctal"),
    ("touch", "touoh"), ("trace", "traoe"), ("track", "traok"), ("trade", "trabe"),
    ("train", "traim"), ("trait", "traif"), ("trend", "tremd"), ("trial", "triai"),
    ("trick", "triok"), ("trust", "trusf"), ("truth", "truff"), ("tuple", "tuqle"),
    ("turns", "turms"), ("twice", "twioe"), ("types", "tyqes"), ("under", "umder"),
    ("union", "uniom"), ("units", "umits"), ("unity", "umity"), ("until", "umtil"),
    ("upper", "uqqer"), ("usage", "usaqe"), ("users", "uscrs"), ("usual", "usuel"),
    ("valid", "valib"), ("value", "valuc"), ("vault", "vaulf"), ("verbs", "vcrbs"),
    ("views", "vicws"), ("visit", "visif"), ("vital", "vitai"), ("vivid", "vivib"),
    ("voice", "voioe"), ("votes", "vctes"), ("water", "wafcr"), ("waves", "wavcs"),
    ("where", "whcrc"), ("which", "whioh"), ("while", "whilc"), ("white", "whife"),
    ("whole", "whcle"), ("width", "wibth"), ("words", "wcrds"), ("works", "wcrks"),
    ("world", "wcrld"), ("worse", "wcrse"), ("worst", "wcrst"), ("worth", "wcrth"),
    ("would", "wculd"), ("write", "wrife"), ("wrong", "wrcng"), ("wrote", "wrcte"),
    ("yield", "yicld"), ("young", "youmq"), ("zones", "zcnes"),
    # Medium 6-7 letter pairs
    ("action", "actiom"), ("active", "aotivc"), ("actual", "aetual"), ("adjust", "abjust"),
    ("anchor", "amchor"), ("answer", "amswer"), ("appear", "aqqear"), ("around", "aroumd"),
    ("aspect", "aspeot"), ("assert", "asscrt"), ("assign", "assiqn"), ("assume", "assune"),
    ("atomic", "atomio"), ("author", "authcr"), ("backup", "baokup"), ("banner", "bamner"),
    ("before", "befcre"), ("behind", "behimd"), ("better", "bctter"), ("beyond", "beycmd"),
    ("binary", "bimary"), ("border", "bcrder"), ("bottom", "bcttom"), ("branch", "bramch"),
    ("bridge", "bridqe"), ("bright", "briqht"), ("broken", "brcken"), ("bucket", "buoket"),
    ("budget", "budqet"), ("buffer", "buffcr"), ("bundle", "bumdle"), ("button", "buttcm"),
    ("camera", "camcra"), ("campus", "canpus"), ("cancel", "camcel"), ("canvas", "camvas"),
    ("carbon", "carbcm"), ("carpet", "carqet"), ("center", "cemter"), ("change", "chanqe"),
    ("charge", "charqe"), ("choice", "choioe"), ("choose", "chccse"), ("circle", "cirole"),
    ("client", "cliemt"), ("closed", "clcsed"), ("coding", "cobing"), ("column", "colunn"),
    ("combat", "conbat"), ("common", "conn0n"), ("comply", "conply"), ("config", "comfig"),
    ("corpus", "ccrpus"), ("costly", "ccstly"), ("county", "coumty"), ("couple", "couqle"),
    ("course", "ccurse"), ("create", "creafe"), ("credit", "crebit"), ("crisis", "crlsis"),
    ("custom", "custcm"), ("damage", "damaqe"), ("danger", "danqer"), ("dealer", "dealcr"),
    ("debate", "debafe"), ("decade", "decabe"), ("decide", "decibe"), ("decode", "decobe"),
    ("defeat", "defeaf"), ("defend", "defemd"), ("define", "defime"), ("degree", "deqree"),
    ("delete", "delcte"), ("demand", "demamd"), ("denote", "dencte"), ("depend", "depemd"),
    ("deploy", "deqloy"), ("derive", "denive"), ("design", "desiqn"), ("desire", "desirc"),
    ("detail", "detaii"), ("detect", "deteot"), ("device", "devioe"), ("differ", "diffcr"),
    ("digest", "diqest"), ("direct", "direot"), ("divide", "divibe"), ("domain", "domaim"),
    ("double", "doublc"), ("driven", "drivcn"), ("driver", "drivcr"), ("during", "durinq"),
    ("editor", "editcr"), ("effect", "effeot"), ("effort", "effcrt"), ("either", "eithcr"),
    ("eleven", "elevcn"), ("emerge", "emerqe"), ("enable", "emable"), ("encode", "encobe"),
    ("ending", "emding"), ("energy", "enerqy"), ("engage", "enqaqe"), ("engine", "enqine"),
    ("enough", "enouqh"), ("ensure", "emsure"), ("entire", "emtire"), ("entity", "emtity"),
    ("equals", "eguals"), ("equity", "eguity"), ("escape", "escaqe"), ("estate", "estafe"),
    ("ethics", "ethios"), ("evolve", "evclve"), ("exceed", "exceeb"), ("except", "exceqt"),
    ("excess", "exccss"), ("expand", "expamd"), ("expect", "expeot"), ("expert", "exqert"),
    ("export", "exqcrt"), ("extend", "extemd"), ("extent", "extemt"), ("fabric", "fabrio"),
    ("factor", "factcr"), ("failed", "failcd"), ("fairly", "fairiy"), ("family", "fanily"),
    ("faster", "fastcr"), ("father", "fathcr"), ("faulty", "faulfy"), ("fellow", "fellcw"),
    ("female", "fenale"), ("figure", "fiqure"), ("filter", "filtcr"), ("finder", "fimder"),
    ("finger", "finqer"), ("finish", "fimish"), ("fiscal", "fisoal"), ("flight", "fliqht"),
    ("folder", "fclder"), ("follow", "fcllow"), ("forced", "fcrced"), ("forest", "fcrest"),
    ("forget", "fcrget"), ("formal", "fcrmal"), ("format", "fcrmat"), ("former", "fcrmer"),
    ("foster", "fcster"), ("fought", "fcught"), ("fourth", "fcurth"), ("freeze", "frecze"),
    ("french", "fremch"), ("friend", "friemd"), ("future", "fufure"), ("galaxy", "qalaxy"),
    ("garden", "qarden"), ("gather", "qather"), ("gender", "qender"), ("gentle", "qentle"),
    ("german", "qerman"), ("global", "qlobal"), ("golden", "qolden"), ("ground", "qround"),
    ("growth", "qrowth"), ("guilty", "quilty"), ("handle", "hamdle"), ("happen", "haqqen"),
    ("hardly", "harbly"), ("header", "heaber"), ("health", "healfh"), ("height", "heiqht"),
    ("hidden", "hibden"), ("higher", "hiqher"), ("holder", "hclder"), ("honest", "hcnest"),
    ("impact", "inpaot"), ("import", "inqcrt"), ("income", "imcome"), ("indeed", "imdeed"),
    ("infant", "imfant"), ("inform", "imform"), ("injury", "imjury"), ("inline", "imline"),
    ("insert", "imsert"), ("inside", "imside"), ("insist", "imsist"), ("intact", "imtaot"),
    ("intake", "imtake"), ("intent", "imtent"), ("invest", "imvest"), ("invite", "imvite"),
    ("island", "islamd"), ("itself", "itsclf"), ("jacket", "jaoket"), ("jersey", "jcrsey"),
    ("joined", "jcined"), ("junior", "juni0r"), ("keeper", "kccper"), ("kernel", "kermel"),
    ("kidney", "kibney"), ("knight", "kniqht"), ("labels", "labcls"), ("ladder", "labder"),
    ("lambda", "lanbda"), ("laptop", "laqtop"), ("larger", "larqer"), ("lately", "lafely"),
    ("latest", "lafest"), ("launch", "laumch"), ("lawyer", "lawycr"), ("layout", "laycut"),
    ("leader", "leaber"), ("league", "leaque"), ("leaves", "leavcs"), ("legacy", "leqacy"),
    ("legend", "leqend"), ("length", "lenqth"), ("lesson", "lesscm"), ("letter", "lettcr"),
    ("lights", "liqhfs"), ("likely", "likcly"), ("linear", "limear"), ("linked", "limked"),
    ("liquid", "liguid"), ("listen", "lisfen"), ("little", "litfle"), ("living", "livinq"),
    ("loaded", "lcaded"), ("loader", "lcader"), ("locale", "lccale"), ("locate", "lccate"),
    ("locked", "lccked"), ("logger", "lcgger"), ("longer", "lonqer"), ("lookup", "lcckup"),
    ("losing", "lcsing"), ("lounge", "loumqe"), ("luxury", "luxuny"), ("magnet", "maqnet"),
    ("mainly", "maimly"), ("making", "makinq"), ("manage", "manaqe"), ("manner", "mamner"),
    ("manual", "mamual"), ("margin", "marqin"), ("marine", "marime"), ("marked", "markcd"),
    ("marker", "markcr"), ("market", "markcf"), ("markup", "markuq"), ("master", "mastcr"),
    ("matrix", "matr1x"), ("matter", "mattcr"), ("mature", "mafure"), ("medium", "mebium"),
    ("member", "menber"), ("memory", "memcry"), ("mental", "memtal"), ("mentor", "memtor"),
    ("merely", "mercly"), ("merged", "merqed"), ("merger", "merqer"), ("method", "methcb"),
    ("metric", "metrio"), ("middle", "mibdle"), ("mining", "miminq"), ("minute", "mimute"),
    ("mirror", "mirrcr"), ("mobile", "mcbile"), ("modern", "mcdern"), ("modify", "mcdify"),
    ("module", "mcdule"), ("moment", "mcnent"), ("monkey", "mcnkey"), ("mostly", "mcstly"),
    ("mother", "mcther"), ("motion", "mctiom"), ("motive", "mctive"), ("moving", "mcvlnq"),
    ("murder", "murber"), ("museum", "muscum"), ("mutual", "mufual"), ("myself", "mysclf"),
    ("narrow", "narrcw"), ("nation", "natiom"), ("native", "nafivc"), ("nature", "nafure"),
    ("nearby", "neanby"), ("nearly", "neariy"), ("needle", "neebie"), ("nested", "nesfed"),
    ("neural", "ncural"), ("newton", "newtcm"), ("nights", "niqhfs"), ("nobody", "ncbody"),
    ("normal", "ncrmal"), ("notice", "nctioe"), ("notion", "nctiom"), ("number", "nunber"),
    ("object", "objeot"), ("obtain", "obtaim"), ("office", "offioe"), ("offset", "offscf"),
    ("online", "omline"), ("opened", "oqened"), ("opener", "oqener"), ("oppose", "oqqose"),
    ("option", "optiom"), ("orange", "oranqe"), ("orders", "ordcrs"), ("origin", "oriqin"),
    ("output", "outqut"), ("oxford", "oxfcrd"), ("packed", "paoked"), ("packet", "paoket"),
    ("padded", "pabded"), ("palace", "palaoe"), ("panels", "pamels"), ("papers", "paqers"),
    ("parent", "paremt"), ("parish", "parlsh"), ("partly", "parfly"), ("passed", "passcd"),
    ("patent", "pafent"), ("patrol", "patrcl"), ("patron", "patrcm"), ("paying", "payinq"),
    ("pencil", "pemoil"), ("people", "peoqle"), ("pepper", "peqqer"), ("period", "pericb"),
    ("permit", "pernlt"), ("person", "perscm"), ("phrase", "qhrase"), ("picked", "pioked"),
    ("pickup", "piokup"), ("pieces", "pieoes"), ("pillar", "piilar"), ("planet", "plamet"),
    ("player", "playcr"), ("please", "pleasc"), ("plenty", "plemty"), ("pocket", "pccket"),
    ("poetry", "pcetry"), ("points", "pcints"), ("police", "pclioe"), ("policy", "pclicy"),
    ("polish", "pclish"), ("portal", "pcrtal"), ("poster", "pcster"), ("potato", "pctato"),
    ("powder", "pcwder"), ("praise", "praisc"), ("prayer", "praycr"), ("prefer", "prefcr"),
    ("prefix", "preflx"), ("pretty", "preffy"), ("prices", "prioes"), ("priest", "pricsf"),
    ("prince", "primce"), ("prints", "primts"), ("prison", "priscm"), ("profit", "prcfit"),
    ("prompt", "prcmpt"), ("proper", "prcper"), ("proven", "prcvcn"), ("public", "publio"),
    ("pulled", "puiled"), ("punish", "pumish"), ("purely", "purcly"), ("purple", "purqle"),
    ("pursue", "pursuc"), ("pushed", "pushcd"), ("puzzle", "puzzie"), ("python", "pythcm"),
    ("quarry", "guarry"), ("quartz", "guartz"), ("queued", "qucued"), ("quoted", "qucted"),
    ("rabbit", "rabbif"), ("racial", "racioi"), ("radius", "rabius"), ("raised", "raiscb"),
    ("random", "ramdom"), ("ranged", "ranqed"), ("ranger", "ranqer"), ("ranked", "ramked"),
    ("rarely", "rarcly"), ("rather", "rathcr"), ("rating", "rafinq"), ("ratios", "ratics"),
    ("reader", "reaber"), ("really", "reaily"), ("reason", "reascm"), ("recall", "reoall"),
    ("recent", "reccnt"), ("recipe", "reoipe"), ("record", "reccrd"), ("reduce", "rebuee"),
    ("reform", "refcrm"), ("refuge", "refuqe"), ("refuse", "refusc"), ("regard", "reqard"),
    ("regime", "reqime"), ("region", "reqion"), ("regret", "reqret"), ("reject", "rejeot"),
    ("relate", "relafe"), ("relief", "relicf"), ("reload", "relcad"), ("remain", "remaim"),
    ("remark", "renark"), ("remedy", "remeby"), ("remind", "remimd"), ("remote", "remcte"),
    ("remove", "remcve"), ("render", "remder"), ("rental", "remtal"), ("repair", "reqair"),
    ("repeat", "reqeat"), ("replay", "reqlay"), ("report", "reqort"), ("rescue", "resouc"),
    ("reside", "resibe"), ("resign", "resiqn"), ("resist", "resisf"), ("resort", "rescrt"),
    ("result", "resulf"), ("resume", "resune"), ("retail", "refail"), ("retain", "refain"),
    ("retire", "refire"), ("return", "refurn"), ("reveal", "revcal"), ("review", "revicw"),
    ("revise", "revisc"), ("revolt", "revclt"), ("reward", "rewarb"), ("rhythm", "rhyfhm"),
    ("ribbon", "ribbcm"), ("riding", "ribing"), ("rights", "riqhfs"), ("rising", "risinq"),
    ("ritual", "rifual"), ("robust", "rcbust"), ("rocket", "rccket"), ("roller", "rcller"),
    ("rotate", "rctate"), ("rotten", "rctten"), ("router", "rcuter"), ("rubber", "rubbcr"),
    ("ruling", "rulinq"), ("runner", "rumner"), ("sacred", "saored"), ("safety", "safcfy"),
    ("salary", "saiary"), ("sample", "sanple"), ("saving", "savinq"), ("saying", "sayinq"),
    ("scalar", "soalar"), ("scaled", "soaled"), ("scaler", "soaler"), ("schema", "sohema"),
    ("scheme", "soheme"), ("school", "sohool"), ("scored", "sccred"), ("scorer", "sccrer"),
    ("screen", "scrcen"), ("script", "scriqt"), ("scroll", "scrcll"), ("search", "searoh"),
    ("season", "seascm"), ("second", "seccnd"), ("secret", "seorct"), ("sector", "sectcr"),
    ("secure", "seourc"), ("seeing", "seeinq"), ("select", "seleot"), ("seller", "scller"),
    ("senate", "semate"), ("sender", "semder"), ("senior", "semior"), ("sensor", "semscr"),
    ("series", "serics"), ("server", "servcr"), ("settle", "seffle"), ("severe", "sevcre"),
    ("shadow", "shabcw"), ("shaped", "shaqed"), ("shared", "sharcb"), ("sheets", "shcets"),
    ("shield", "shicld"), ("shifts", "shiffs"), ("should", "shculd"), ("shower", "shcwer"),
    ("shrink", "shrimk"), ("signal", "siqnal"), ("signed", "siqned"), ("silent", "silemt"),
    ("silver", "silvcr"), ("simple", "sinple"), ("simply", "sinply"), ("singer", "sinqer"),
    ("single", "sinqle"), ("sister", "sisfcr"), ("sizing", "sizinq"), ("sketch", "sketoh"),
    ("sleeve", "sleevc"), ("sliced", "slioed"), ("slider", "sliber"), ("slight", "sliqht"),
    ("smooth", "smcoth"), ("socket", "sccket"), ("sodium", "scbium"), ("softer", "scfter"),
    ("solely", "sclcly"), ("solved", "sclved"), ("solver", "sclver"), ("sorted", "scrted"),
    ("sought", "scught"), ("source", "scurce"), ("soviet", "scviet"), ("spaces", "spaoes"),
    ("sparse", "sqarse"), ("speech", "speeoh"), ("speeds", "specds"), ("sphere", "sqhere"),
    ("spiral", "sqiral"), ("spirit", "sqirit"), ("spoken", "spcken"), ("spread", "sqread"),
    ("spring", "sqring"), ("square", "sguare"), ("stable", "stablc"), ("staged", "staqed"),
    ("stairs", "sfairs"), ("stance", "sfance"), ("static", "sfatio"), ("statue", "sfatue"),
    ("status", "sfatus"), ("steady", "steaby"), ("stolen", "stclen"), ("stored", "stcred"),
    ("strain", "straim"), ("strand", "stramd"), ("stream", "strcam"), ("street", "strcet"),
    ("stress", "strcss"), ("strict", "striot"), ("stride", "stribe"), ("strike", "striko"),
    ("string", "strinq"), ("strips", "strlps"), ("stroke", "strcke"), ("strong", "strcng"),
    ("struck", "struok"), ("studio", "stubio"), ("submit", "subnit"), ("subtle", "subfle"),
    ("suburb", "subunb"), ("sudden", "subden"), ("suffer", "suffcr"), ("suffix", "sufflx"),
    ("summer", "sunmer"), ("summit", "sunmit"), ("supply", "suqqly"), ("surely", "surcly"),
    ("survey", "survcy"), ("switch", "switoh"), ("symbol", "synbol"), ("syntax", "symtax"),
    ("system", "sysfem"), ("tables", "tablcs"), ("tablet", "tabicf"), ("tackle", "taokle"),
    ("tactic", "taotio"), ("tailor", "tailcr"), ("taking", "takinq"), ("talent", "talemt"),
    ("target", "tarqet"), ("taught", "tauqht"), ("temple", "tenple"), ("tenant", "temant"),
    ("tender", "temder"), ("tennis", "temnis"), ("tensor", "temscr"), ("tenure", "temure"),
    ("termed", "terned"), ("tested", "tesfed"), ("tester", "tesfcr"), ("thanks", "thamks"),
    ("theory", "thccry"), ("thirty", "thirfy"), ("though", "thouqh"), ("thread", "threab"),
    ("threat", "threaf"), ("thrive", "thrlve"), ("throat", "thrcat"), ("throne", "thrcne"),
    ("thrown", "thrcwn"), ("thrust", "thrusf"), ("ticket", "tioket"), ("timber", "tinber"),
    ("timely", "tinely"), ("timing", "timinq"), ("tissue", "tissuc"), ("titles", "titlcs"),
    ("toggle", "tcggle"), ("tokens", "tckens"), ("tongue", "tonque"), ("topics", "tcpics"),
    ("toward", "tcward"), ("traced", "traoed"), ("tracks", "traoks"), ("trader", "traber"),
    ("tragic", "traqio"), ("trains", "traims"), ("traits", "traifs"), ("trauma", "trauna"),
    ("travel", "travcl"), ("treaty", "treafy"), ("trends", "tremds"), ("trials", "triais"),
    ("tribal", "tribai"), ("tricks", "trioks"), ("triple", "triqle"), ("trophy", "trcphy"),
    ("trying", "tryinq"), ("tunnel", "tumnel"), ("tuples", "tuqles"), ("turkey", "turkcy"),
    ("turned", "turmed"), ("twelve", "twelvc"), ("twenty", "twemty"), ("typing", "tyqinq"),
    ("unable", "umable"), ("unfair", "umfair"), ("unfold", "umfold"), ("unique", "umique"),
    ("united", "umited"), ("unless", "umless"), ("unlike", "umlike"), ("unlock", "umlock"),
    ("unpack", "umpaok"), ("unseen", "umseen"), ("unused", "umused"), ("update", "uqbate"),
    ("upload", "uqload"), ("upward", "uqward"), ("urgent", "urqent"), ("usable", "usablc"),
    ("useful", "uscful"), ("valley", "vaiiey"), ("valued", "valucd"), ("values", "valucs"),
    ("vanish", "vamish"), ("varied", "varicb"), ("varies", "varics"), ("vector", "veotcr"),
    ("velvet", "velvct"), ("vendor", "vemdor"), ("verify", "venify"), ("versus", "versns"),
    ("vessel", "vesscl"), ("victim", "viotim"), ("victor", "viotcr"), ("videos", "vibecs"),
    ("viewer", "vicwer"), ("violet", "viclet"), ("violin", "viclin"), ("virtue", "virfue"),
    ("vision", "visiom"), ("visual", "visuai"), ("voiced", "voioed"), ("volume", "vclume"),
    ("voters", "vcters"), ("voting", "vcting"), ("waited", "waifed"), ("walker", "walkcr"),
    ("wallet", "waiiet"), ("wander", "wamder"), ("wanted", "wamted"), ("warmth", "warnth"),
    ("warned", "warmed"), ("washer", "washcr"), ("wealth", "wealfh"), ("weapon", "weaqon"),
    ("weekly", "weckly"), ("weight", "weiqht"), ("whilst", "whilsf"), ("wholly", "whclly"),
    ("wicked", "wioked"), ("widget", "widqet"), ("window", "wimdow"), ("winner", "wimner"),
    ("winter", "wimter"), ("wiring", "wirinq"), ("wisdom", "wisdcm"), ("within", "withim"),
    ("wizard", "wizarb"), ("wooden", "wccden"), ("worker", "wcrker"), ("worlds", "wcrlds"),
    ("worthy", "wcrthy"), ("wright", "wriqht"), ("writer", "wrifer"), ("writes", "wrifes"),
    ("yellow", "yellcw"), ("yields", "yiclds"), ("zenith", "zemith"), ("zombie", "zcmbie"),
]

DENSE_TEMPLATES = [
    (
        "In Section 4.2, we evaluate the {w1} across multiple baseline configurations under standard "
        "experimental protocols. Previous analyses indicate that small variations in the observed data "
        "can alter the final distribution significantly. During the second pass, the {w2} remains "
        "consistent with the recorded measurements reported in Table 3 and Appendix B."
    ),
    (
        "Recent empirical studies examine how each {w1} interacts with noisy acquisition pipelines "
        "across diverse document collections. Although standard preprocessing stabilizes global layout "
        "alignment, local ambiguity persists near dense boundaries. Consequently, verifying the {w2} "
        "directly from pixel evidence is essential before aggregating downstream statistics."
    ),
    (
        "To isolate confounding factors, we first measure the {w1} using a fixed evaluation protocol "
        "without altering the underlying encoder weights. Independent replications confirm that minor "
        "shifts in typography or line spacing rarely affect coarse structure. Nevertheless, when the "
        "same {w2} reappears in the closing remark, autoregressive decoders often over-regularize it."
    ),
    (
        "Table 2 summarizes the primary {w1} observed across twelve held-out validation splits from "
        "technical publications and archival scans. Every entry was audited independently to ensure "
        "exact character-level fidelity under low resolution. In the subsequent paragraph, the {w2} "
        "illustrates why local visual support must override high-frequency lexical expectations."
    ),
    (
        "According to the quarterly review, {w1} was recorded verbatim from the original printed sheet "
        "before any automated normalization step ran. Reviewers noted that closely spaced glyphs in "
        "multi-column pages frequently trigger silent corrections; therefore, the exact string {w2} "
        "must be preserved without substituting a more frequent dictionary neighbor."
    ),
    (
        "When transcribing historical manuals, notice how {w1} appears near the margin of paragraph "
        "three alongside numeric footnotes and brief captions. Even under mild optical blur or uneven "
        "illumination, the printed characters in {w2} remain distinguishable upon close inspection."
    ),
    (
        "In our ablation study, replacing the contextual prefix around {w1} changed the downstream "
        "prediction despite identical target pixels. Controlling for font family and kerning width, "
        "we verify whether the decoder faithfully copies {w2} rather than echoing earlier context."
    ),
    (
        "Finally, Appendix C lists every {w1} alongside its corresponding page coordinates and block "
        "identifier for reproducible auditing. All systems are instructed to output {w2} literally "
        "as printed in the source image, preserving exact spelling and punctuation."
    ),
]

EASY_TEMPLATES = [
    "In this section, we first inspect the {w1} in detail. Later, the {w2} appears again in the summary.",
    "The initial report mentions {w1} as a reference point. In the final line, the {w2} is listed verbatim.",
    "During review, the term {w1} was checked carefully. Subsequently, the {w2} remained visible on page two.",
    "Our analysis begins with {w1} under standard lighting. At the end, the {w2} is printed without edits.",
]

ZH_PAIRS = [
    ("这份技术报告详细记录了实验参数的配置过程。", "这份技术报告详细记录了实验参數的配置过程。", "参数", "参數"),
    ("系统在凌晨三点完成了全量数据的备份任务。", "系统在凌晨三点完成了全量数据的背份任务。", "备份", "背份"),
    ("请务必核对发票抬头以及收款账户的完整信息。", "请务必核对发票抬头以及收款账尸的完整信息。", "账户", "账尸"),
    ("本次评测覆盖了印刷体文档与复杂表格场景。", "本次评测覆盖了印刷体文档与复杂表各场景。", "表格", "表各"),
    ("研究人员对视觉特征与语言先验进行了定量分析。", "研究人员对视觉特征与语言先检进行了定量分析。", "先验", "先检"),
    ("该协议明确规定了双方在交付阶段的违约责任。", "该协议明确规定了双方在交付阶段的违约贵任。", "责任", "贵任"),
    ("我们在标准测试集上统计了字符级编辑距离指标。", "我们在标准测试集上统计了字符级编辑距禽指标。", "距离", "距禽"),
    ("项目组按计划完成了第三季度的里程碑验收。", "项目组按计划完成了第三季度的里程碑验改。", "验收", "验改"),
    ("会议纪要应当忠实反映现场讨论的原始表述。", "会议纪要应当忠实反映现场讨论的原始表术。", "表述", "表术"),
    ("档案数字化流程要求保留原始纸面上的每一个字符。", "档案数字化流程要求保留原始纸面上的每一个字付。", "字符", "字付"),
    ("模型在低分辨率扫描件上容易受上下文干扰。", "模型在低分辨率扫描件上容易受上下文干拢。", "干扰", "干拢"),
    ("审核人员发现原始凭证中存在一处明显的拼写差异。", "审核人员发现原始凭证中存在一处明显的拼写差昇。", "差异", "差昇"),
    ("算法优化的重点在于降低推理延迟与显存占用。", "算法优化的重点在于降低推理延迟与显存战用。", "占用", "战用"),
    ("实验结果表明局部视觉证据可以纠正先验偏差。", "实验结果表明局部视觉证据可以纠正先验扁差。", "偏差", "扁差"),
    ("该条款适用于合同签署后的所有补充附件。", "该条款适用于合同签署后的所有补充附伴。", "附件", "附伴"),
    ("请按照附件清单逐项核查设备编号与序列号。", "请按照附件清单逐项核查设备编号与序例号。", "序列", "序例"),
    ("工程团队对分布式训练框架进行了稳定性压测。", "工程团队对分布式训练框架进行了稳定性压侧。", "压测", "压侧"),
    ("历史记录显示该设备曾在去年冬季发生过短暂故障。", "历史记录显示该设备曾在去年冬季发生过短暂故樟。", "故障", "故樟"),
    ("新版规范对公式排版与标点符号提出了明确要求。", "新版规范对公式排版与标点符号提出了明确要术。", "要求", "要术"),
    ("本次调研收集了来自十二所高校的公开样本数据。", "本次调研收集了来自十二所高校的公开样木数据。", "样本", "样木"),
    ("系统日志完整记录了每次请求的时间戳与返回状态。", "系统日志完整记录了每次请求的时间戳与返回壮态。", "状态", "壮态"),
    ("对比实验验证了轻量级适配模块在多模型上的泛化性。", "对比实验验证了轻量级适配模块在多模型上的泛华性。", "泛化", "泛华"),
    ("该方案无需修改推理流程即可保持原生吞吐速度。", "该方案无需修改推理流程即可保持原生吞肚速度。", "吞吐", "吞肚"),
    ("在真实拍摄场景下光照不均会加剧局部识别歧义。", "在真实拍摄场景下光照不均会加剧局部识别歧议。", "歧义", "歧议"),
    ("财务报表附注说明了本年度研发费用的归集口径。", "财务报表附注说明了本年度研发费用的归集口经。", "口径", "口经"),
    ("请保留原始文本中的所有专有名词与特殊缩写。", "请保留原始文本中的所有专有名词与特殊缩与。", "缩写", "缩与"),
    ("检测模块负责定位页面中的段落标题与孤立公式。", "检测模块负责定位页面中的段落标题与孤立公试。", "公式", "公试"),
    ("数据清洗阶段严格剔除了与评测集重叠的文档编号。", "数据清洗阶段严格剔除了与评测集重叠的文档编亏。", "编号", "编亏"),
    ("跨架构实验覆盖了混合注意力与标准解码器模型。", "跨架构实验覆盖了混合注意力与标准解码器模刑。", "模型", "模刑"),
    ("最终结论基于未见过的盲测集统计结果得出。", "最终结论基于未见过的盲测集统计结果得岀。", "得出", "得岀"),
]

# Zero-leakage 4-character Chinese BPE-merged compounds (visual lookalikes + adjacent swaps).
# Programmatically filtered against eval spans; covers the L13 lookahead whole-word merge regime.
ZH_4CHAR_PAIRS = [
    ("技术创新", "技术创亲"), ("基础设施", "基础设拖"), ("社会保障", "社会保章"),
    ("市场监管", "市场监官"), ("人才培养", "人才培样"), ("质量控制", "质量控利"),
    ("交通运输", "交通运愉"), ("医疗卫生", "医疗卫牛"), ("能源转型", "能源转开"),
    ("金融服务", "金融服条"), ("网络安全", "网络安金"), ("文化传承", "文化传成"),
    ("生态系统", "生态系纯"), ("工业制造", "工业制浩"), ("教育改革", "教育改草"),
    ("城市规划", "城市规画"), ("资源配置", "资源配直"), ("风险防控", "风险防空"),
    ("战略合作", "战略合件"), ("公共服务", "公共服条"), ("产业升级", "产业升及"),
    ("知识产权", "知识产杈"), ("信息安全", "信息安金"), ("农业生产", "农业生严"),
    ("财政预算", "财政预管"), ("项目审批", "项目审比"), ("应急管理", "应急管埋"),
    ("物流配送", "物流配关"), ("节能减排", "节能减非"), ("数字经济", "数字经挤"),
    ("绿色低碳", "绿色低炭"), ("对外开放", "对外开妨"), ("区域协调", "区域协周"),
    ("城乡融合", "城乡融台"), ("精准施策", "精准施第"), ("深化改革", "深化改草"),
    ("结构调整", "结构调正"), ("转型升级", "转型升及"), ("规范管理", "规范管埋"),
    ("科学决策", "科学决第"), ("统筹协调", "统筹协周"), ("综合治理", "综合治埋"),
    ("提质增效", "提质增交"), ("稳步推进", "稳步推讲"), ("持续改善", "持续改盖"),
    ("全面落实", "全面落买"), ("依法治理", "依法治埋"), ("协同创新", "协同创亲"),
    ("技术创新", "技术新创"), ("基础设施", "基础施设"), ("社会保障", "社会障保"),
    ("市场监管", "市场管监"), ("人才培养", "人才养培"), ("质量控制", "质量制控"),
    ("医疗卫生", "医疗生卫"), ("网络安全", "网络全安"), ("生态系统", "生态统系"),
    ("城市规划", "城市划规"), ("资源配置", "资源置配"), ("战略合作", "战略作合"),
]

ZH_DENSE_TEMPLATES = [
    "根据年度工作简报，各部门在推进{w1}的过程中严格落实了阶段性验收标准，并在第三季度复核材料中再次明确了{w2}的实施细则与责任边界。",
    "本次专题调研围绕{w1}展开了系统梳理，汇总了来自多地一线单位的原始记录；附录表格同时保留了关于{w2}的逐字转录文本，供后续复查核对。",
    "会议纪要指出，当前阶段的重点任务在于夯实{w1}基础能力，避免因人为改写造成信息失真；在总结段落中，原稿对{w2}的表述应按纸面字形完整保留。",
    "档案数字化规范要求在识别{w1}相关条款时严禁擅自替换形近字或调整字序，以确保历史凭证中的{w2}条目与原始扫描页面保持逐字符一致。",
]


# ---------------------------------------------------------------------------
# 2. Cross-Platform Font Auto-Discovery & Rendering
# ---------------------------------------------------------------------------

def discover_zh_fonts(extra_font_dir: Path | None = None) -> list[str]:
    """Return all available local CJK font files for diverse Chinese rendering."""
    zh_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/mnt/c/Windows/Fonts/msyh.ttc",
        "/mnt/c/Windows/Fonts/simsun.ttc",
        "/mnt/c/Windows/Fonts/simhei.ttf",
    ]
    zh_fonts = [p for p in zh_candidates if Path(p).exists()]
    search_roots = []
    if extra_font_dir and extra_font_dir.exists():
        search_roots.append(extra_font_dir)
    if not zh_fonts:
        for d in (Path("/usr/share/fonts"), Path("/usr/local/share/fonts")):
            if d.exists():
                search_roots.append(d)
    for root in search_roots:
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() not in (".ttf", ".otf", ".ttc"):
                continue
            low = p.name.lower()
            if any(k in low for k in ("cjk", "wqy", "simsun", "simhei", "msyh", "han", "droidsansfallback")):
                if str(p) not in zh_fonts:
                    zh_fonts.append(str(p))
    return zh_fonts


def discover_fonts(extra_font_dir: Path | None = None) -> tuple[list[str], str | None]:
    en_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf",
        "/usr/share/fonts/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ]
    en_fonts = [p for p in en_candidates if Path(p).exists()]
    zh_fonts = discover_zh_fonts(extra_font_dir)
    zh_font = zh_fonts[0] if zh_fonts else None

    search_roots = []
    if extra_font_dir and extra_font_dir.exists():
        search_roots.append(extra_font_dir)
    if not en_fonts:
        for d in (Path("/usr/share/fonts"), Path("/usr/local/share/fonts")):
            if d.exists():
                search_roots.append(d)

    for root in search_roots:
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() not in (".ttf", ".otf", ".ttc"):
                continue
            low = p.name.lower()
            if len(en_fonts) < 4 and any(k in low for k in ("dejavu", "liberation", "nimbus", "free", "ubuntu", "arial", "times")):
                if "bold" not in low and "italic" not in low and str(p) not in en_fonts:
                    en_fonts.append(str(p))

    if not en_fonts:
        raise RuntimeError(
            "No Latin TrueType/OpenType fonts found! Install `fonts-dejavu-core` or pass --font-dir."
        )
    return en_fonts, zh_font


def render_block(
    text: str,
    font_path: str,
    font_size: int,
    wrap_width: int,
    rng: random.Random,
    degrade: bool,
    heavy_blur: bool = False,
) -> Image.Image:
    font = ImageFont.truetype(font_path, font_size)
    lines = textwrap.wrap(text, width=wrap_width) if wrap_width > 0 else [text]
    pad = rng.randint(6, 12)
    lh = max(font_size + 2, int(font_size * rng.uniform(1.16, 1.28)))
    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    w = max(int(dummy.textlength(ln, font=font)) for ln in lines) + 2 * pad
    h = lh * len(lines) + 2 * pad
    bg = rng.randint(245, 255)
    fg = rng.randint(10, 40)
    img = Image.new("RGB", (max(w, 80), max(h, 36)), (bg, bg, bg))
    draw = ImageDraw.Draw(img)
    for li, ln in enumerate(lines):
        draw.text((pad, pad + li * lh), ln, fill=(fg, fg, fg), font=font)
    if heavy_blur:
        # Heavy optical blur / low-res / JPEG to teach VC-Gate to keep language prior active (g -> 0)
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.5, 2.5)))
        if rng.random() < 0.6:
            sc = rng.uniform(0.55, 0.78)
            img = img.resize((max(32, int(img.width * sc)), max(20, int(img.height * sc))), Image.Resampling.BILINEAR)
            img = img.resize((max(w, 80), max(h, 36)), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(35, 65))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    elif degrade:
        if rng.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 0.75)))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(55, 85))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


def degrade_real(img: Image.Image, rng: random.Random) -> Image.Image:
    out = img
    # Mild Real5-like acquisition perturbations: skew, lighting/contrast, blur, downscale, JPEG
    if rng.random() < 0.35:
        angle = rng.uniform(-1.8, 1.8)
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(245, 245, 245))
    if rng.random() < 0.45:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.84, 1.12))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.82, 1.15))
    if rng.random() < 0.55:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 0.85)))
    if rng.random() < 0.50:
        w, h = out.size
        sc = rng.uniform(0.75, 0.92)
        out = out.resize((max(32, int(w * sc)), max(20, int(h * sc))), Image.Resampling.BILINEAR)
        out = out.resize((w, h), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=rng.randint(50, 82))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---------------------------------------------------------------------------
# 2b. 100% Synthetic Formula & Table KL Anchors (Zero OmniDocBench / Real5 Data!)
# ---------------------------------------------------------------------------

SYNTH_FORMULAS: list[str] = [
    r"E = mc^2 + \frac{p^2}{2m}",
    r"\int_{0}^{\infty} e^{-\lambda x} \, dx = \frac{1}{\lambda}",
    r"\sum_{i=1}^{n} (x_i - \bar{x})^2 = \sum_{i=1}^{n} x_i^2 - n\bar{x}^2",
    r"\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N} y_i \log p_\theta(x_i)",
    r"\nabla_{\theta} J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) R_t\right]",
    r"f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)",
    r"\lim_{n \to \infty} \left(1 + \frac{r}{n}\right)^n = e^r",
    r"\frac{\partial u}{\partial t} = \alpha \left(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2}\right)",
    r"P(A \mid B) = \frac{P(B \mid A) P(A)}{P(B)}",
    r"\|Ax - b\|_2^2 + \lambda \|x\|_2^2 \to \min_x",
    r"\det(A - \lambda I) = 0, \quad A v = \lambda v",
    r"\sin^2\theta + \cos^2\theta = 1, \quad \tan\theta = \frac{\sin\theta}{\cos\theta}",
    r"\hat{\beta} = (X^T X + \lambda I)^{-1} X^T y",
    r"H(p, q) = -\sum_{x} p(x) \log q(x) = H(p) + D_{\mathrm{KL}}(p \| q)",
    r"\sigma(z_j) = \frac{e^{z_j}}{\sum_{k=1}^{K} e^{z_k}}",
    r"a_n = a_1 + (n - 1)d, \quad S_n = \frac{n(a_1 + a_n)}{2}",
    r"\oint_{\partial S} \mathbf{F} \cdot d\mathbf{r} = \iint_{S} (\nabla \times \mathbf{F}) \cdot d\mathbf{S}",
    r"\sqrt{a^2 + b^2} \geq \frac{a + b}{\sqrt{2}}",
    r"x_{k+1} = x_k - \eta_k \frac{g_k}{\sqrt{v_k} + \epsilon}",
    r"\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V",
    r"\prod_{k=1}^{n} \left(1 - \frac{1}{p_k^s}\right)^{-1} = \sum_{m=1}^{\infty} \frac{1}{m^s}",
    r"\binom{n}{k} = \frac{n!}{k!(n-k)!}, \quad \sum_{k=0}^{n} \binom{n}{k} = 2^n",
    r"F(s) = \int_{0}^{\infty} f(t) e^{-st} \, dt",
    r"\mathrm{Var}(aX + bY) = a^2 \mathrm{Var}(X) + b^2 \mathrm{Var}(Y) + 2ab\,\mathrm{Cov}(X, Y)",
    r"y(t) = A e^{-\gamma t} \cos(\omega t + \phi)",
    r"\frac{d}{dx}\left(\frac{u(x)}{v(x)}\right) = \frac{u'(x)v(x) - u(x)v'(x)}{v(x)^2}",
    r"\sum_{k=0}^{\infty} r^k = \frac{1}{1 - r}, \quad |r| < 1",
    r"T(n) = 2T\left(\frac{n}{2}\right) + O(n \log n)",
    r"\Phi(z) = \frac{1}{2}\left[1 + \mathrm{erf}\left(\frac{z}{\sqrt{2}}\right)\right]",
    r"\mu_k = \frac{1}{N_k}\sum_{x_i \in C_k} x_i, \quad \Sigma_k = \frac{1}{N_k}\sum_{x_i \in C_k}(x_i - \mu_k)(x_i - \mu_k)^T",
    r"\log_b(xy) = \log_b x + \log_b y, \quad \log_b(x^p) = p \log_b x",
    r"\frac{1}{f} = \frac{1}{d_o} + \frac{1}{d_i}",
    r"PV = nRT, \quad \Delta U = Q - W",
    r"R_{\text{eq}}^{-1} = \sum_{i=1}^{m} R_i^{-1}",
    r"z = r(\cos\theta + i\sin\theta) = r e^{i\theta}",
    r"\|u + v\|_p \leq \|u\|_p + \|v\|_p, \quad p \geq 1",
    r"\int_{a}^{b} f(x) g'(x)\,dx = \left[f(x)g(x)\right]_a^b - \int_a^b f'(x)g(x)\,dx",
    r"\rho(X, Y) = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y}",
    r"J(\mathbf{w}) = \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^{n} \max(0, 1 - y_i \mathbf{w}^T \mathbf{x}_i)",
    r"c_n = \frac{1}{2\pi} \int_{-\pi}^{\pi} f(x) e^{-inx} \, dx",
]

_SYNTH_TBL_HEADERS_EN = [
    ["Metric", "Baseline", "Method A", "Method B", "Delta"],
    ["Quarter", "Revenue", "Cost", "Margin (%)", "YoY"],
    ["Layer", "Hidden", "Heads", "Params (M)", "Latency (ms)"],
    ["Dataset", "Samples", "Precision", "Recall", "F1"],
    ["Region", "Q1", "Q2", "Q3", "Q4"],
]
_SYNTH_TBL_HEADERS_ZH = [
    ["指标名称", "第一季度", "第二季度", "第三季度", "第四季度"],
    ["设备编号", "额定功率", "运行状态", "维护周期", "备注"],
    ["实验分组", "样本量", "准确率(%)", "召回率(%)", "耗时(s)"],
    ["部门", "预算(万)", "实际支出", "执行率", "结余"],
    ["项目阶段", "计划节点", "完成度", "负责人", "验收结果"],
]
_SYNTH_TBL_CELLS_EN = ["Alpha", "Beta", "Gamma", "Delta", "ResNet", "ViT-B", "North", "South", "East", "West", "Train", "Valid", "Test"]
_SYNTH_TBL_CELLS_ZH = ["模块甲", "模块乙", "华东区", "华北区", "华南区", "正常", "待检", "通过", "复核", "方案一", "方案二", "一期", "二期"]


def render_formula_block(latex: str, rng: random.Random, degrade: bool) -> Image.Image:
    """Render a synthetic math formula image locally via matplotlib mathtext (zero external files)."""
    bg_val = rng.randint(246, 255) / 255.0
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(6.4, 1.3), dpi=rng.randint(135, 175))
        fig.patch.set_facecolor((bg_val, bg_val, bg_val))
        fs = rng.randint(15, 21)
        fig.text(0.5, 0.5, f"${latex}$", fontsize=fs, ha="center", va="center", color=(0.06, 0.06, 0.06))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.14, facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    except Exception:
        # Fallback if a formula uses a TeX macro unavailable in mathtext
        img = Image.new("RGB", (480, 64), (int(bg_val * 255),) * 3)
        draw = ImageDraw.Draw(img)
        draw.text((14, 20), latex, fill=(20, 20, 20))
    return degrade_real(img, rng) if degrade else img


def render_table_block(
    headers: list[str],
    rows: list[list[str]],
    font_path: str,
    rng: random.Random,
    degrade: bool,
    borderless: bool = False,
) -> Image.Image:
    """Render a synthetic boxed or academic three-line table image with PIL."""
    fs = rng.randint(13, 16)
    font = ImageFont.truetype(font_path, fs)
    all_rows = [headers] + rows
    n_cols = len(headers)
    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    col_w = [
        max(int(dummy.textlength(str(r[c]), font=font)) for r in all_rows) + rng.randint(18, 28)
        for c in range(n_cols)
    ]
    row_h = fs + rng.randint(12, 18)
    pad = rng.randint(10, 16)
    w = sum(col_w) + 2 * pad
    h = row_h * len(all_rows) + 2 * pad
    bg = rng.randint(246, 255)
    fg = rng.randint(12, 35)
    line_c = rng.randint(40, 85)
    img = Image.new("RGB", (w, h), (bg, bg, bg))
    draw = ImageDraw.Draw(img)

    # Horizontal rules
    y0 = pad
    y_end = pad + row_h * len(all_rows)
    if borderless:
        # Academic three-line table (top, header-bottom, bottom)
        draw.line([(pad, y0), (w - pad, y0)], fill=(line_c,) * 3, width=2)
        draw.line([(pad, y0 + row_h), (w - pad, y0 + row_h)], fill=(line_c,) * 3, width=1)
        draw.line([(pad, y_end), (w - pad, y_end)], fill=(line_c,) * 3, width=2)
    else:
        for ri in range(len(all_rows) + 1):
            y = y0 + ri * row_h
            draw.line([(pad, y), (w - pad, y)], fill=(line_c,) * 3, width=1)
        x = pad
        for ci in range(n_cols + 1):
            draw.line([(x, y0), (x, y_end)], fill=(line_c,) * 3, width=1)
            if ci < n_cols:
                x += col_w[ci]

    for ri, r in enumerate(all_rows):
        x = pad
        y = y0 + ri * row_h + (row_h - fs) // 2 - 1
        for ci, cell in enumerate(r):
            draw.text((x + 8, y), str(cell), fill=(fg, fg, fg), font=font)
            x += col_w[ci]

    return degrade_real(img, rng) if degrade else img


def _build_synth_structural_anchors(
    en_fonts: list[str],
    zh_fonts: list[str],
    n_struct: int,
    rng: random.Random,
) -> list[dict]:
    """Build 100% synthetic formula & table KL anchors (strictly ZERO OmniDocBench / Real5 data)."""
    if n_struct <= 0:
        return []
    n_form = n_struct // 2
    n_tbl = n_struct - n_form
    out: list[dict] = []

    formulas = list(SYNTH_FORMULAS)
    rng.shuffle(formulas)
    for i in range(n_form):
        lat = formulas[i % len(formulas)]
        out.append(
            dict(
                kind="synth_formula",
                source="synthetic_structural",
                quadrant="Q2_normal_clear",
                task="formula",
                gt=f"$$\n{lat}\n$$",
                latex=lat,
                prompt="Formula Recognition:",
                degrade=(rng.random() < 0.40),
            )
        )

    for i in range(n_tbl):
        use_zh = bool(zh_fonts) and (i % 2 == 0)
        hdrs = list(rng.choice(_SYNTH_TBL_HEADERS_ZH if use_zh else _SYNTH_TBL_HEADERS_EN))
        n_rows = rng.randint(3, 5)
        rows = []
        for _ in range(n_rows):
            label = rng.choice(_SYNTH_TBL_CELLS_ZH if use_zh else _SYNTH_TBL_CELLS_EN)
            nums = [
                f"{rng.uniform(10.0, 99.9):.1f}" if rng.random() < 0.7 else str(rng.randint(10, 999))
                for _ in range(len(hdrs) - 1)
            ]
            rows.append([label] + nums)
        html_rows = ["<tr>" + "".join(f"<td>{c}</td>" for c in hdrs) + "</tr>"]
        for r in rows:
            html_rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
        html_gt = "<table>" + "".join(html_rows) + "</table>"
        font_p = zh_fonts[i % len(zh_fonts)] if use_zh else en_fonts[i % len(en_fonts)]
        out.append(
            dict(
                kind="synth_table",
                source="synthetic_structural",
                quadrant="Q2_normal_clear",
                task="table",
                gt=html_gt,
                headers=hdrs,
                rows=rows,
                font=font_p,
                borderless=(rng.random() < 0.30),
                prompt="Table Recognition:",
                degrade=(rng.random() < 0.40),
            )
        )
    return out


# ---------------------------------------------------------------------------
# 3. Leak-Free Data Preparation & Split Management
# ---------------------------------------------------------------------------

def select_eval_suites(bench_root: Path, eval_mode: str = "pilot", seed: int = 20261228):
    rng = random.Random(seed)
    full_eval_path = bench_root / "full_suite/full_paddle_eval.jsonl"
    if not full_eval_path.exists():
        raise FileNotFoundError(f"Missing evaluation manifest: {full_eval_path}")
    full_eval = [
        json.loads(l)
        for l in full_eval_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    server_vis_path = bench_root / "public_mini/server_vis.jsonl"
    server_vis = (
        [json.loads(l) for l in server_vis_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if server_vis_path.exists()
        else []
    )

    # Forbid EVERY CHAOS & VisCGEC target/prior span across full_paddle_eval.jsonl, server_vis.jsonl, AND all 500 raw CHAOS-Bench pages
    forbidden: set[str] = set()
    for r in full_eval + server_vis:
        if r.get("source") in ("chaos_bench_block", "viscgec"):
            for sp in r.get("spans", []):
                for k in ("visible", "prior"):
                    if sp.get(k):
                        forbidden.add(sp[k].lower())
    raw_chaos_path = bench_root / "raw/CHAOS-Bench/CHAOS-Bench/CHAOS-Bench.jsonl"
    if raw_chaos_path.exists():
        for line in raw_chaos_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for ch in r.get("change", []):
                for k in ("ocr_ans", "origin_ans"):
                    if ch.get(k):
                        forbidden.add(str(ch[k]).lower())

    if eval_mode == "pilot":
        def take(src: str, task: str, k: int):
            sub = [r for r in full_eval if r.get("source") == src and r.get("task") == task]
            rng.shuffle(sub)
            return sub[:k]

        suites = {
            "chaos": take("chaos_bench_block", "text", 100),
            "server_vis": server_vis,
            "omnidoc_clear": (
                take("omnidocbench_block", "text", 40)
                + take("omnidocbench_block", "formula", 20)
                + take("omnidocbench_block", "table", 20)
            ),
            "real5_degraded": (
                take("real5_omnidocbench_block", "text", 40)
                + take("real5_omnidocbench_block", "formula", 20)
                + take("real5_omnidocbench_block", "table", 20)
            ),
        }
    elif eval_mode == "full":
        suites = {
            "chaos": [r for r in full_eval if r.get("source") == "chaos_bench_block"],
            "viscgec_full": [r for r in full_eval if r.get("source") == "viscgec"],
            "server_vis": server_vis,
            "omnidoc_clear": [r for r in full_eval if r.get("source") == "omnidocbench_block"],
            "real5_degraded": [r for r in full_eval if r.get("source") == "real5_omnidocbench_block"],
        }
    else:
        raise ValueError(f"Unknown eval_mode: {eval_mode}")

    return suites, forbidden


def _build_omni_block_anchors(
    bench_root: Path,
    omni_pool: list[dict],
    n_omni: int,
    rng: random.Random,
    *,
    structural_only: bool = True,
) -> list[dict]:
    """Extract zero-skip block-level crops from disjoint OmniDocBench train pages.

    When `structural_only=True` (default), focuses OmniDocBench pure-KL anchors on structural
    modalities (`formula` + `table`, ~50/50 split) that are not covered by `cf_en`/`cf_zh`,
    avoiding redundant printed-prose pure-KL anchors that conflict with counterfactual English
    BPE calibration (printed prose is already KL-anchored on 98%+ non-conflict tokens of `cf_en`/`cf_zh`).
    Strictly restricted to pages already present in `omni_pool` (`full_train_pool.jsonl`).
    """
    omni_json = bench_root / "raw/OmniDocBench/OmniDocBench.json"
    if not omni_json.exists() or n_omni <= 0:
        return []

    page_map: dict[str, tuple[Path, dict]] = {}
    for r in omni_pool:
        img_p = (bench_root / r["image"]).resolve()
        if img_p.exists():
            page_map[img_p.name] = (img_p, r)
    if not page_map:
        return []

    omni_pages = json.loads(omni_json.read_text(encoding="utf-8"))
    by_task: dict[str, list[dict]] = {"text": [], "formula": [], "table": []}
    for page in omni_pages:
        fname = Path((page.get("page_info") or {}).get("image_path", "")).name
        if fname not in page_map:
            continue
        img_p, src_rec = page_map[fname]
        for det in page.get("layout_dets", []):
            if det.get("ignore"):
                continue
            cat = det.get("category_type", "")
            poly = det.get("poly") or []
            if len(poly) < 8:
                continue
            xs = poly[0::2]
            ys = poly[1::2]
            x1, y1, x2, y2 = float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))
            if (x2 - x1) < 16 or (y2 - y1) < 12:
                continue
            if cat in ("text_block", "title"):
                gt = (det.get("text") or "").strip()
                task, prompt = "text", "OCR:"
            elif cat == "equation_isolated":
                gt = (det.get("latex") or "").strip()
                task, prompt = "formula", "Formula Recognition:"
            elif cat == "table":
                gt = (det.get("html") or "").strip()
                task, prompt = "table", "Table Recognition:"
            else:
                continue
            if not gt or len(gt) > 900:
                continue
            by_task[task].append(
                dict(
                    kind="real_anchor",
                    source="omnidocbench",
                    quadrant=src_rec.get("quadrant") or "Q2_normal_clear",
                    task=task,
                    gt=gt,
                    prompt=prompt,
                    image_path=str(img_p),
                    bbox=[x1, y1, x2, y2],
                    degrade=(rng.random() < 0.40),
                )
            )

    for lst in by_task.values():
        rng.shuffle(lst)

    if structural_only and (by_task["formula"] or by_task["table"]):
        # Allocate structural KL anchors (~50% formula, ~50% table; cap at 80 to keep KL budget balanced)
        target_n = min(n_omni, 80)
        q_tbl = min(len(by_task["table"]), target_n // 2)
        q_form = min(len(by_task["formula"]), target_n - q_tbl)
        chosen = by_task["formula"][:q_form] + by_task["table"][:q_tbl]
        if len(chosen) < target_n:
            rest = by_task["formula"][q_form:] + by_task["table"][q_tbl:]
            chosen.extend(rest[: target_n - len(chosen)])
        return chosen

    # Fallback: balanced 3-modality allocation
    q_form = min(len(by_task["formula"]), round(n_omni * 0.25))
    q_tbl = min(len(by_task["table"]), round(n_omni * 0.25))
    q_txt = min(len(by_task["text"]), n_omni - q_form - q_tbl)
    chosen = by_task["text"][:q_txt] + by_task["formula"][:q_form] + by_task["table"][:q_tbl]
    if len(chosen) < n_omni:
        rest = by_task["text"][q_txt:] + by_task["formula"][q_form:] + by_task["table"][q_tbl:]
        rng.shuffle(rest)
        chosen.extend(rest[: n_omni - len(chosen)])
    return chosen


def build_training_dataset(
    bench_root: Path,
    forbidden: set[str],
    en_fonts: list[str],
    zh_font: str | None,
    difficulty: str = "hard",
    n_en_pairs: int = 90,
    n_real_anchor: int = 180,
    seed: int = 20261228,
) -> list[dict]:
    rng = random.Random(seed + 101)
    clean_bank = []
    seen = set()
    for o, x in EN_WORD_BANK:
        if o.lower() in forbidden or x.lower() in forbidden or o.lower() in seen:
            continue
        seen.add(o.lower())
        clean_bank.append((o, x))
    # Stratify word lengths (~50% long >=8, ~35% medium 6-7, ~15% short <=5) to cover full document vocabulary
    long_w = [p for p in clean_bank if len(p[0]) >= 8]
    med_w = [p for p in clean_bank if 6 <= len(p[0]) <= 7]
    short_w = [p for p in clean_bank if len(p[0]) <= 5]
    for grp in (long_w, med_w, short_w):
        rng.shuffle(grp)
    q_long = min(len(long_w), round(n_en_pairs * 0.50))
    q_short = min(len(short_w), round(n_en_pairs * 0.15))
    q_med = min(len(med_w), n_en_pairs - q_long - q_short)
    clean_bank = long_w[:q_long] + med_w[:q_med] + short_w[:q_short]
    if len(clean_bank) < n_en_pairs:
        rest = long_w[q_long:] + med_w[q_med:] + short_w[q_short:]
        rng.shuffle(rest)
        clean_bank.extend(rest[: n_en_pairs - len(clean_bank)])
    rng.shuffle(clean_bank)

    records: list[dict] = []
    templates = DENSE_TEMPLATES if difficulty == "hard" else EASY_TEMPLATES
    for idx, (o, x) in enumerate(clean_bank):
        tmpl = templates[idx % len(templates)]
        for case, (w1, w2) in (("OO", (o, o)), ("OX", (o, x)), ("XO", (x, o)), ("XX", (x, x))):
            txt = tmpl.format(w1=w1, w2=w2)
            records.append(
                dict(
                    kind="cf_en",
                    case=case,
                    gt=txt,
                    focus_words=[w1, w2],
                    task="text",
                    font=en_fonts[(idx + hash(case)) % len(en_fonts)],
                    font_size=rng.choice([11, 12, 13, 14]) if difficulty == "hard" else rng.randint(18, 24),
                    wrap_width=rng.randint(64, 78) if difficulty == "hard" else rng.randint(44, 58),
                    degrade=(rng.random() < (0.35 if difficulty == "hard" else 0.25)),
                )
            )

    zh_font_list: list[str] = []
    if isinstance(zh_font, (list, tuple)):
        zh_font_list = [f for f in zh_font if f]
    elif zh_font:
        zh_font_list = [zh_font]
        # Discover sibling CJK fonts (e.g. msyh/simsun/simhei) if available on disk
        for f in discover_zh_fonts():
            if f not in zh_font_list:
                zh_font_list.append(f)

    if zh_font_list:
        for idx, (s_o, s_x, w_o, w_x) in enumerate(ZH_PAIRS):
            if w_o.lower() in forbidden or w_x.lower() in forbidden:
                continue
            for case, txt, fw in (("O", s_o, w_o), ("X", s_x, w_x)):
                records.append(
                    dict(
                        kind="cf_zh",
                        case=case,
                        gt=txt,
                        focus_words=[fw],
                        task="text",
                        font=zh_font_list[(idx + hash(case)) % len(zh_font_list)],
                        font_size=rng.choice([13, 14, 16]) if difficulty == "hard" else rng.randint(22, 30),
                        wrap_width=0,
                        degrade=(rng.random() < 0.35),
                    )
                )
        # 4-character BPE-merged Chinese compounds in dense paragraphs (4-way OO/OX/XO/XX quads)
        zh4_clean = [
            (o, x) for (o, x) in ZH_4CHAR_PAIRS
            if o.lower() not in forbidden and x.lower() not in forbidden
        ]
        rng.shuffle(zh4_clean)
        n_zh4 = min(len(zh4_clean), max(30, n_en_pairs // 4))
        for idx, (o, x) in enumerate(zh4_clean[:n_zh4]):
            tmpl = ZH_DENSE_TEMPLATES[idx % len(ZH_DENSE_TEMPLATES)]
            for case, (w1, w2) in (("OO", (o, o)), ("OX", (o, x)), ("XO", (x, o)), ("XX", (x, x))):
                txt = tmpl.format(w1=w1, w2=w2)
                records.append(
                    dict(
                        kind="cf_zh",
                        case=case,
                        gt=txt,
                        focus_words=[w1, w2],
                        task="text",
                        font=zh_font_list[(idx + hash(case)) % len(zh_font_list)],
                        font_size=rng.choice([13, 14, 15, 16]) if difficulty == "hard" else rng.randint(20, 26),
                        wrap_width=rng.randint(24, 34) if difficulty == "hard" else rng.randint(20, 26),
                        degrade=(rng.random() < 0.35),
                    )
                )
    else:
        print("[WARN] No CJK font found; skipping synthetic Chinese BPE pairs.", flush=True)

    # Structural KL anchors (formula + table): 100% locally synthesized!
    # Strict benchmark policy: NEVER use OmniDocBench / Real5 / CHAOS images in training
    # because those benchmarks have no official train/test split (100% zero-shot evaluation).
    n_struct = min(80, max(20, n_real_anchor // 4)) if n_real_anchor > 0 else 0
    if n_struct > 0:
        records.extend(_build_synth_structural_anchors(en_fonts, zh_font_list, n_struct, rng))

    # Real handwriting anchors: strictly restricted to VisCGEC's OFFICIAL `train/` split
    # (never `valid/` or `test/`, and also excluding legacy `server_vis.jsonl`).
    pool_path = bench_root / "full_suite/full_train_pool.jsonl"
    if pool_path.exists() and n_real_anchor > 0:
        sv_excl: set[str] = set()
        sv_path = bench_root / "public_mini/server_vis.jsonl"
        if sv_path.exists():
            for line in sv_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec_sv = json.loads(line)
                    if rec_sv.get("image"):
                        sv_excl.add(rec_sv["image"])
        pool = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        vis_norm = [
            r for r in pool
            if r.get("source") == "viscgec"
            and "/train/" in str(r.get("image", "")).replace("\\", "/")
            and r.get("quadrant") == "Q3_degraded_normal"
            and r.get("gt")
            and r.get("image") not in sv_excl
        ]
        vis_faith = [
            r for r in pool
            if r.get("source") == "viscgec"
            and "/train/" in str(r.get("image", "")).replace("\\", "/")
            and r.get("quadrant") == "Q1_faithful"
            and r.get("gt")
            and r.get("image") not in sv_excl
        ]
        rng.shuffle(vis_norm)
        rng.shuffle(vis_faith)

        rem_vis = max(0, n_real_anchor - n_struct)
        n_vnorm = min(len(vis_norm), int(round(rem_vis * 0.45)))
        n_vfaith = min(len(vis_faith), rem_vis - n_vnorm)

        for r in vis_norm[:n_vnorm] + vis_faith[:n_vfaith]:
            img_p = (bench_root / r["image"]).resolve()
            if img_p.exists():
                records.append(
                    dict(
                        kind="real_anchor",
                        source=r.get("source"),
                        quadrant=r.get("quadrant"),
                        task=r.get("task") or "text",
                        gt=r["gt"],
                        prompt=r.get("prompt"),
                        image_path=str(img_p),
                        degrade=False,
                    )
                )
    return records


# ---------------------------------------------------------------------------
# 4. Multi-Architecture Model Adapter (PaddleOCR-VL / OvisOCR3 / OXR-1.0)
# ---------------------------------------------------------------------------

def infer_arch(model_path: str, arch_arg: str) -> str:
    if arch_arg != "auto":
        return arch_arg
    low = model_path.lower()
    if "ovis" in low:
        return "ovis"
    if "oxr" in low:
        return "oxr"
    return "paddle"


def resolve_model_path(model_path: str | None, arch: str) -> str:
    if model_path:
        return model_path
    env_map = {
        "paddle": ("OCR_MODEL_PADDLE18", "PaddlePaddle/PaddleOCR-VL-1.8"),
        "ovis": ("OCR_MODEL_OVISOCR3", "AIDC-AI/OvisOCR3"),
        "oxr": ("OCR_MODEL_OXR1", ""),
    }
    env_key, default = env_map.get(arch, ("OCR_MODEL_PADDLE18", ""))
    val = os.environ.get(env_key, "").strip()
    if val:
        return val
    if default:
        return default
    raise ValueError(f"Please pass --model-path or set ${env_key}")


class VLMRunner:
    """Unified wrapper across PaddleOCR-VL-1.8/1.6, OvisOCR3, and OXR-1.0."""

    def __init__(self, model_path: str, arch: str, device: str = "cuda:0", longest_edge: int = 1003520):
        self.model_path = model_path
        self.arch = arch
        self.device = device
        self.longest_edge = longest_edge
        self.prompts: dict[str, str] = {}
        self.proc_kwargs: dict = {}

        if arch == "oxr":
            from ocr_mech.adapters.oxr import load_oxr

            self.oxr = load_oxr(model_path, device=device, dtype=torch.bfloat16)
            self.model = self.oxr.llm
            self.tok = self.oxr.text_tokenizer
            self.processor = None
            self.prompts = {
                "text": "Convert the document to markdown.",
                "table": "Convert the document to markdown.",
                "formula": "Convert the document to markdown.",
                "document": "Convert the document to markdown.",
            }
        else:
            local_only = Path(model_path).exists()
            self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=local_only)
            self.tok = self.processor.tokenizer
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                local_files_only=local_only,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).to(device)
            if arch == "paddle":
                size = dict(self.processor.image_processor.size, longest_edge=longest_edge)
                self.proc_kwargs = {"processor_kwargs": {"images_kwargs": {"size": size}}}
                self.prompts = {
                    "text": "OCR:",
                    "table": "Table Recognition:",
                    "formula": "Formula Recognition:",
                    "document": "OCR:",
                }
            elif arch == "ovis":
                for task, fname, fallback in (
                    ("text", "plain_ocr", "Extract all visible text faithfully without correction."),
                    ("table", "document_markdown", "Convert the table into HTML format faithfully."),
                    ("formula", "formula_recognition", "Convert the formula into LaTeX format."),
                ):
                    pfile = Path(model_path) / "prompts" / f"{fname}.txt"
                    self.prompts[task] = pfile.read_text(encoding="utf-8").strip() if pfile.exists() else fallback
                self.prompts["document"] = self.prompts["table"]
            else:
                raise ValueError(f"Unsupported arch: {arch}")

        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

    def get_prompt(self, task: str, explicit_prompt: str | None = None) -> str:
        if self.arch == "paddle" and explicit_prompt:
            return explicit_prompt
        return self.prompts.get(task, self.prompts.get("text", "OCR:"))

    def discover_attn_layers(self) -> tuple[list[int], dict[int, list[str]]]:
        """Dynamically find all LLM decoder layers that expose self_attn.{q,k,v,o}_proj."""
        attn_projs = {"q_proj", "k_proj", "v_proj", "o_proj"}
        by_layer: dict[int, list[str]] = {}
        for name, _ in self.model.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in attn_projs:
                continue
            if "visual" in name or "vision" in name:
                continue
            m = re.search(r"layers\.(\d+)\.self_attn\.", name)
            if not m:
                continue
            li = int(m.group(1))
            by_layer.setdefault(li, []).append(name)
        layers = sorted(by_layer.keys())
        if not layers:
            raise RuntimeError(f"Could not find LLM self_attn layers in {self.model_path}")
        return layers, by_layer

    def discover_mlp_layers(self) -> tuple[list[int], dict[int, list[str]]]:
        """Dynamically find all LLM decoder layers that expose mlp.{gate,up,down}_proj."""
        mlp_projs = {"gate_proj", "up_proj", "down_proj"}
        by_layer: dict[int, list[str]] = {}
        for name, _ in self.model.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in mlp_projs:
                continue
            if "visual" in name or "vision" in name:
                continue
            m = re.search(r"layers\.(\d+)\.mlp\.", name)
            if not m:
                continue
            li = int(m.group(1))
            by_layer.setdefault(li, []).append(name)
        layers = sorted(by_layer.keys())
        return layers, by_layer

    def resolve_arm_mlp_layers(self, arm_name: str) -> list[int]:
        """Return mechanism-selected late overwrite MLP layers (empty for attention-only arms)."""
        if arm_name not in ("crvc_circuit", "crvc_circuit_mid", "crvc_lens", "crvc_lens_mid", "crvc_vcgate"):
            return []
        mlp_layers, _ = self.discover_mlp_layers()
        if not mlp_layers:
            return []
        hi = max(mlp_layers)
        if self.arch == "paddle" and hi == 17:
            # Exact causal overwrite MLP spikes from post-CRVC mechanistic audit: L13, L15, L17
            return [li for li in (13, 15, 17) if li in mlp_layers]
        if self.arch == "ovis" and hi == 23:
            return [li for li in (19, 21, 23) if li in mlp_layers]
        if self.arch == "oxr" and hi == 27:
            return [li for li in (23, 25, 27) if li in mlp_layers]
        # Generic fallback: last 3 strided late MLP layers including final layer
        cand = sorted({max(0, hi - 4), max(0, hi - 2), hi})
        return [li for li in cand if li in mlp_layers]

    def resolve_lens_layer_idx(self) -> int:
        """Primary mid-late overwrite layer index for intermediate Logit-Lens calibration."""
        all_layers, _ = self.discover_attn_layers()
        hi = max(all_layers)
        if self.arch == "paddle" and hi == 17:
            return 13
        if self.arch == "ovis" and 19 in all_layers:
            return 19
        if self.arch == "oxr" and hi == 27:
            return 23
        return all_layers[min(len(all_layers) - 1, int(round(0.72 * len(all_layers))))]

    def resolve_lens_modules(self):
        """Return (layer_idx, layer_module, final_norm_module, unembed_weight) on the underlying LLM."""
        layer_idx = self.resolve_lens_layer_idx()
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        if hasattr(base, "model") and hasattr(base.model, "language_model"):
            lm = base.model.language_model
        elif hasattr(base, "model") and hasattr(base.model, "layers"):
            lm = base.model
        else:
            raise RuntimeError(f"Could not locate language_model layers for Logit-Lens hook on {self.arch}")
        layer_mod = lm.layers[layer_idx]
        norm_mod = lm.norm
        unembed_w = base.get_output_embeddings().weight
        return layer_idx, layer_mod, norm_mod, unembed_w

    def resolve_arm_layers(
        self,
        arm_name: str,
        explicit_target_layers: list[int] | None = None,
        seed: int = 20261228,
    ) -> list[int] | None:
        all_layers, _ = self.discover_attn_layers()
        if arm_name in ("hard_full", "hard_no_kl", "easy_full", "crvc_full"):
            return None  # all LLM self_attn layers

        if explicit_target_layers:
            targeted = [li for li in explicit_target_layers if li in all_layers]
        elif self.arch == "paddle" and max(all_layers) == 17:
            targeted = [12, 13, 14, 15, 16]
        elif self.arch == "ovis":
            # Full-attention layers in Qwen3.5 Hybrid are [3, 7, 11, 15, 19, 23]; pick late half
            targeted = all_layers[len(all_layers) // 2 :]
        elif self.arch == "oxr" and max(all_layers) == 27:
            targeted = [19, 20, 21, 22, 23, 24, 25, 26]
        else:
            # Generic fallback: ~30% mid-late layers [0.60 .. 0.92]
            n = len(all_layers)
            lo = int(round(0.60 * n))
            hi = max(lo + 1, int(round(0.92 * n)))
            targeted = all_layers[lo:hi]

        if arm_name in ("crvc_circuit", "crvc_lens"):
            # Mechanism-completed late overwrite circuit: includes final layer (L17 on Paddle)
            if self.arch == "paddle" and max(all_layers) == 17:
                return [12, 13, 14, 15, 16, 17]
            if self.arch == "ovis":
                return all_layers[len(all_layers) // 2 :]
            if self.arch == "oxr" and max(all_layers) == 27:
                return list(range(19, 28))
            n = len(all_layers)
            return all_layers[int(round(0.60 * n)) :]
        if arm_name in ("crvc_circuit_mid", "crvc_lens_mid", "crvc_vcgate"):
            if self.arch == "paddle" and max(all_layers) == 17:
                return [8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
            if self.arch == "ovis":
                return all_layers[len(all_layers) // 3 :]
            if self.arch == "oxr" and max(all_layers) == 27:
                return list(range(13, 28))
            n = len(all_layers)
            return all_layers[int(round(0.45 * n)) :]
        if arm_name == "crvc_midlate":
            if self.arch == "paddle" and max(all_layers) == 17:
                return [8, 9, 10, 11, 12, 13, 14, 15, 16]
            if self.arch == "ovis":
                return all_layers[len(all_layers) // 3 :]
            if self.arch == "oxr" and max(all_layers) == 27:
                return list(range(13, 27))
            n = len(all_layers)
            lo = int(round(0.45 * n))
            hi = max(lo + 1, int(round(0.92 * n)))
            return all_layers[lo:hi]
        if arm_name in ("hard_targeted", "crvc_targeted", "crvc_no_margin"):
            return targeted
        if arm_name == "hard_early":
            return all_layers[: len(targeted)]
        if arm_name == "hard_random":
            rng = random.Random(seed + 777)
            return sorted(rng.sample(all_layers, len(targeted)))
        raise ValueError(f"Unknown training arm: {arm_name}")

    def attach_lora(
        self,
        layer_subset: list[int] | None,
        lora_r: int = 16,
        mlp_layer_subset: list[int] | None = None,
    ):
        from peft import LoraConfig, get_peft_model

        all_layers, by_layer = self.discover_attn_layers()
        chosen_layers = all_layers if layer_subset is None else sorted(set(layer_subset) & set(all_layers))
        targets = [m for li in chosen_layers for m in by_layer[li]]
        chosen_mlp: list[int] = []
        if mlp_layer_subset:
            all_mlp, mlp_by_layer = self.discover_mlp_layers()
            chosen_mlp = sorted(set(mlp_layer_subset) & set(all_mlp))
            targets.extend(m for li in chosen_mlp for m in mlp_by_layer[li])
        if not targets:
            raise RuntimeError(f"No LoRA target modules matched layers={layer_subset} mlp={mlp_layer_subset}")

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(self.model, lora_cfg)
        self.model = peft_model
        if self.arch == "oxr":
            self.oxr.llm = peft_model
        return chosen_layers, targets

    def load_and_merge_adapter(
        self,
        adapter_dir: Path,
        vcgate_tau: float | None = None,
        vcgate_override: float | None = None,
    ):
        from peft import PeftModel

        # Clean up any previous dynamic VC-Gate hooks if re-loading
        prev_ctrl = getattr(self, "vc_gate", None)
        if prev_ctrl is not None:
            prev_ctrl.remove()
            self.vc_gate = None

        gate_ckpt = Path(adapter_dir) / "vc_gate.pt"
        if gate_ckpt.exists():
            from ocr_mech.interventions.vc_gate import VCGateController

            wrapped = PeftModel.from_pretrained(self.model, str(adapter_dir), is_trainable=False).eval()
            for p in wrapped.parameters():
                p.requires_grad_(False)
            self.model = wrapped
            if self.arch == "oxr":
                self.oxr.llm = wrapped
            ctrl = VCGateController.from_pretrained(
                Path(adapter_dir),
                device=self.device,
                tau=vcgate_tau,
                hard_override=vcgate_override,
            )
            n_hooked = ctrl.attach(self.model)
            self.vc_gate = ctrl
            print(
                f"[vc_gate] Loaded dynamic gated adapter ({n_hooked} LoRA modules, "
                f"tau={ctrl.tau}, override={ctrl.hard_override}) <- {adapter_dir}",
                flush=True,
            )
            return

        wrapped = PeftModel.from_pretrained(self.model, str(adapter_dir), is_trainable=False)
        merged = wrapped.merge_and_unload().eval().requires_grad_(False)
        self.model = merged
        if self.arch == "oxr":
            self.oxr.llm = merged

    def merge_and_unload(self):
        merged = self.model.merge_and_unload().eval().requires_grad_(False)
        self.model = merged
        if self.arch == "oxr":
            self.oxr.llm = merged

    def encode_train_example(self, img: Image.Image, prompt: str, gt_text: str):
        """Return (forward_kwargs, prompt_len, full_ids_list) or None if too long."""
        if self.arch == "oxr":
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            p_ids, pixels, grid = self.oxr.preprocess_inputs(msgs)
            p_ids = p_ids.to(self.device)
            pixels = pixels.to(self.device, torch.bfloat16)
            grid = grid.to(self.device)
            vis_emb = self.oxr.merge_multimodal(p_ids, pixels, grid)
            resp_ids = self.tok.encode(gt_text, add_special_tokens=False)
            if self.tok.eos_token_id is not None:
                resp_ids = resp_ids + [self.tok.eos_token_id]
            prompt_len = vis_emb.size(1)
            if len(resp_ids) <= 1 or prompt_len + len(resp_ids) > 1400:
                return None
            resp_t = torch.tensor([resp_ids], device=self.device, dtype=torch.long)
            emb_layer = self.model.get_input_embeddings()
            full_emb = torch.cat([vis_emb, emb_layer(resp_t)], dim=1)
            pos = torch.arange(full_emb.size(1), device=self.device).unsqueeze(0)
            attn_m = torch.ones((1, full_emb.size(1)), device=self.device, dtype=torch.long)
            fwd = dict(inputs_embeds=full_emb, position_ids=pos, attention_mask=attn_m)
            full_ids = [0] * prompt_len + resp_ids
            return fwd, prompt_len, full_ids, resp_t

        msgs_p = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        msgs_f = msgs_p + [{"role": "assistant", "content": [{"type": "text", "text": gt_text}]}]
        p_batch = self.processor.apply_chat_template(
            msgs_p, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            **self.proc_kwargs,
        )
        f_batch = self.processor.apply_chat_template(
            msgs_f, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt",
            **self.proc_kwargs,
        ).to(self.device)
        prompt_len = p_batch["input_ids"].size(1)
        full_ids = f_batch["input_ids"][0].tolist()
        if len(full_ids) <= prompt_len + 1 or len(full_ids) > 1400:
            return None
        resp_t = f_batch["input_ids"][:, prompt_len:]
        return f_batch, prompt_len, full_ids, resp_t

    @torch.inference_mode()
    def generate_one(self, img: Image.Image, prompt: str, max_new: int) -> str:
        if self.arch == "oxr":
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            p_ids, pixels, grid = self.oxr.preprocess_inputs(msgs)
            vis_emb = self.oxr.merge_multimodal(
                p_ids.to(self.device), pixels.to(self.device, torch.bfloat16), grid.to(self.device)
            )
            attn_m = torch.ones((1, vis_emb.size(1)), device=self.device, dtype=torch.long)
            out = self.model.generate(
                inputs_embeds=vis_emb,
                attention_mask=attn_m,
                max_new_tokens=max_new,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tok.eos_token_id,
            )
            return self.tok.decode(out[0], skip_special_tokens=True)

        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        batch = self.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            **self.proc_kwargs,
        ).to(self.device)
        start = batch["input_ids"].size(1)
        out = self.model.generate(**batch, max_new_tokens=max_new, do_sample=False, use_cache=True)
        return self.processor.decode(out[0, start:], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# 5. Token Weighting & Training Loop
# ---------------------------------------------------------------------------

def token_weight_mask(
    tok,
    resp_ids: list[int],
    focus_words: list[str],
    focus_weight: float = 8.0,
) -> list[float]:
    weights = [1.0] * len(resp_ids)
    if not focus_words:
        return weights
    pieces = [tok.decode([tid], skip_special_tokens=True) for tid in resp_ids]
    joined = "".join(pieces)
    spans = []
    cur = 0
    for pc in pieces:
        spans.append((cur, cur + len(pc)))
        cur += len(pc)
    for fw in set(focus_words):
        if not fw:
            continue
        start = 0
        while True:
            pos = joined.find(fw, start)
            if pos < 0:
                break
            end = pos + len(fw)
            for ti, (ts, te) in enumerate(spans):
                if te > pos and ts < end:
                    weights[ti] = focus_weight
            start = end
    return weights


_MATH_SPAN_RE = re.compile(
    r"\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|\\begin\{[^}]+\}.*?\\end\{[^}]+\}|\$(?!\s)[^$\n]+?(?<!\s)\$",
    re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+|\\[^A-Za-z\s]")
_FORMAT_ONLY_RE = re.compile(r"^[\s\\{}\[\]$&^_|]+$")


def rule_equivalence_mask(
    tok,
    resp_ids: list[int],
    task: str = "text",
) -> list[float]:
    """Deterministic span-level rule gate for CRVC.

    Returns 0.0 (KL-anchor only, no conflict boost / margin suppression) for tokens whose
    disagreement with reference logits is confounded by many-to-one markup equivalence:
      - Any formula-task sequence (LaTeX macros like \\bmatrix vs \\array are visually equivalent).
      - Embedded LaTeX math spans ($$...$$, \\[...\\], \\(...\\), $...$, \\begin{...}...\\end{...})
        and HTML layout tags (<table...>, <td>, ...) inside mixed `document` / `table` anchors.
      - Pure whitespace or formatting-only delimiter tokens.
    Substantive visible prose/glyph tokens receive 1.0.
    """
    if task == "formula":
        return [0.0] * len(resp_ids)

    pieces = [tok.decode([tid], skip_special_tokens=True) for tid in resp_ids]
    joined = "".join(pieces)

    # Mark character spans covered by LaTeX math, LaTeX commands, or HTML tags.
    protected = bytearray(len(joined))
    for pattern in (_MATH_SPAN_RE, _HTML_TAG_RE, _LATEX_CMD_RE):
        for m in pattern.finditer(joined):
            s, e = m.span()
            protected[s:e] = b"\x01" * (e - s)

    mask: list[float] = []
    cur = 0
    for pc in pieces:
        nxt = cur + len(pc)
        if not pc or _FORMAT_ONLY_RE.match(pc):
            mask.append(0.0)
        elif any(protected[cur:nxt]):
            mask.append(0.0)
        else:
            mask.append(1.0)
        cur = nxt
    return mask


def compute_crvc_loss(
    stu_lp: torch.Tensor,
    ref_lp: torch.Tensor,
    ref_p: torch.Tensor,
    tgt: torch.Tensor,
    equiv_mask: torch.Tensor,
    *,
    is_cf: bool,
    is_degraded: bool = False,
    kl_only: bool = False,
    focus_weight: float = 8.0,
    kl_weight: float = 0.3,
    anchor_kl_weight: float = 0.35,
    margin_weight: float = 0.5,
    margin_beta: float = 0.5,
    conflict_bias: float = 1.0,
    conflict_temp: float = 1.0,
    use_margin: bool = True,
    mid_hidden: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    unembed_weight: torch.Tensor | None = None,
    lens_weight: float = 0.0,
    lens_beta: float = 0.5,
    lens_margin: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Circuit- & Rule-Verified Conflict Credit Assignment (CRVC) + optional Mid-Layer Logit-Lens Loss.

    Combines:
      1. Pure forward-KL lock (`kl_only=True`) on normal/degraded document anchors so native
         LaTeX macros, punctuation/spacing, HTML table tags, and blurry-scan priors never drift.
      2. Reference-policy conflict margin (rival_lp - gt_lp) to detect prior/boundary hijack
         on counterfactuals and real faithful-conflict lines.
      3. Deterministic span-level rule equivalence gate (`equiv_mask`): masked tokens get
         w_ce = 0.0 and w_kl = 1.0 (zero CE drift on formatting/markup).
      4. Reference entropy sharpness gate + asymmetric token-level DPO margin suppression.
      5. Optional Intermediate Logit-Lens Conflict Margin Loss (`lens_weight > 0`): projects
         `mid_hidden` (e.g. post.L13) ONLY on active conflict tokens (`alpha > 0.25`) through
         the frozen RMSNorm + unembedding difference `(W_rival - W_gt)` to directly suppress the
         mid-late overwrite jump at its source while leaving normal tokens untouched.
    """
    stu_2d = stu_lp.reshape(-1, stu_lp.size(-1))
    ref_2d = ref_lp.reshape(-1, ref_lp.size(-1))
    ref_p_2d = ref_p.reshape(-1, ref_p.size(-1))
    tgt_1d = tgt.reshape(-1)
    idx = torch.arange(tgt_1d.size(0), device=tgt_1d.device)

    ce_tok = -stu_2d[idx, tgt_1d]
    kl_tok = (ref_p_2d * (ref_2d - stu_2d)).sum(dim=-1)

    if kl_only:
        eff_anc_kl = anchor_kl_weight * (1.25 if is_degraded else 1.0)
        kl_loss = kl_tok.mean()
        loss = eff_anc_kl * kl_loss
        return loss, {
            "ce": 0.0,
            "kl": float(kl_loss.detach()),
            "margin": 0.0,
            "lens": 0.0,
            "lens_m": 0.0,
            "conflict_frac": 0.0,
            "alpha_mean": 0.0,
        }

    with torch.no_grad():
        ref_gt_lp = ref_2d[idx, tgt_1d]
        ref_masked = ref_2d.clone()
        ref_masked[idx, tgt_1d] = -1e9
        ref_rival_lp, rival_id = ref_masked.max(dim=-1)

        # Positive delta means the frozen model actively prefers a wrong rival token over GT.
        delta = ref_rival_lp - ref_gt_lp
        conflict = torch.sigmoid((delta + conflict_bias) / max(conflict_temp, 1e-4))

        # Sharpness gate: low entropy + high conflict = confident prior hijack; high entropy = blurry ambiguity.
        entropy = -(ref_p_2d * ref_2d.clamp_min(-50.0)).sum(dim=-1)
        sharpness = (1.0 - entropy / 4.0).clamp(0.25, 1.0)

        alpha = (equiv_mask * sharpness * conflict).clamp(0.0, 1.0)

    max_w = focus_weight if is_cf else max(2.0, 0.5 * focus_weight)
    # Rule-masked tokens (equiv_mask == 0) get w_ce = 0.0 and full KL weight 1.0 (zero formatting drift).
    w_ce = equiv_mask * (1.0 + (max_w - 1.0) * alpha)
    w_kl = (1.0 - alpha).clamp_min(0.05 if is_degraded else 0.0)

    ce_loss = (ce_tok * w_ce).sum() / w_ce.sum().clamp_min(1.0)
    kl_loss = (kl_tok * w_kl).sum() / w_kl.sum().clamp_min(1.0)

    if use_margin and margin_weight > 0.0 and float(alpha.sum().detach()) > 1e-4:
        stu_gt_lp = stu_2d[idx, tgt_1d]
        stu_rival_lp = stu_2d[idx, rival_id]
        implicit_margin = (stu_gt_lp - ref_gt_lp) - (stu_rival_lp - ref_rival_lp)
        margin_tok = -F.logsigmoid(margin_beta * implicit_margin)
        margin_loss = (margin_tok * alpha).sum() / alpha.sum().clamp_min(1.0)
    else:
        margin_loss = torch.zeros((), device=stu_lp.device, dtype=torch.float32)

    lens_loss = torch.zeros((), device=stu_lp.device, dtype=torch.float32)
    lens_m_val = 0.0
    if (
        lens_weight > 0.0
        and mid_hidden is not None
        and norm_weight is not None
        and unembed_weight is not None
    ):
        active = alpha > 0.25
        if active.any():
            h_act = mid_hidden.reshape(-1, mid_hidden.size(-1))[active].float()
            rms = torch.rsqrt(h_act.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
            h_norm = h_act * rms * norm_weight.detach().float()
            w_diff = (
                unembed_weight[rival_id[active]].detach().float()
                - unembed_weight[tgt_1d[active]].detach().float()
            )
            # Exact intermediate Logit-Lens margin: logit_mid(rival) - logit_mid(gt)
            m_mid = (h_norm * w_diff).sum(dim=-1)
            lens_tok = F.softplus(lens_beta * (m_mid + lens_margin))
            w_act = alpha[active]
            lens_loss = (lens_tok * w_act).sum() / w_act.sum().clamp_min(1.0)
            lens_m_val = float(m_mid.mean().detach())

    if is_cf:
        loss = ce_loss + kl_weight * kl_loss + margin_weight * margin_loss + lens_weight * lens_loss
    else:
        eff_anc_kl = anchor_kl_weight * (1.25 if is_degraded else 1.0)
        loss = (
            0.50 * ce_loss
            + eff_anc_kl * kl_loss
            + (0.5 * margin_weight) * margin_loss
            + (0.5 * lens_weight) * lens_loss
        )

    info = {
        "ce": float(ce_loss.detach()),
        "kl": float(kl_loss.detach()),
        "margin": float(margin_loss.detach()),
        "lens": float(lens_loss.detach()),
        "lens_m": lens_m_val,
        "conflict_frac": float((alpha > 0.3).float().mean().detach()),
        "alpha_mean": float(alpha.mean().detach()),
    }
    return loss, info


def compute_vcgate_loss(
    gate_outputs: dict[str, dict[str, torch.Tensor | None]],
    prompt_len: int,
    alpha: torch.Tensor | None,
    *,
    is_kl_only: bool,
    pos_weight: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Balanced token-level self-supervised gate calibration loss.

    - On normal/blurry/structural KL-only anchors: drives gate -> 0.0 (exact frozen base).
    - On conflict-bearing sequences: drives gate -> 1.0 on active sharp-conflict tokens
      (alpha > 0.30) and gate -> 0.0 on normal non-conflict tokens (alpha < 0.08).
    """
    losses = []
    pos_means, neg_means = [], []
    device = None
    for st in gate_outputs.values():
        z_full = st.get("logit")
        if z_full is None:
            continue
        z = z_full[0, prompt_len - 1 : -1, 0].float()
        g = torch.sigmoid(z)
        device = z.device
        if is_kl_only or alpha is None:
            losses.append(F.binary_cross_entropy_with_logits(z, torch.zeros_like(z)))
            neg_means.append(float(g.mean().detach()))
        else:
            pos_m = alpha > 0.30
            neg_m = alpha < 0.08
            st_loss = torch.zeros((), device=z.device, dtype=torch.float32)
            if pos_m.any():
                w_pos = alpha[pos_m]
                p_bce = F.binary_cross_entropy_with_logits(z[pos_m], torch.ones_like(z[pos_m]), reduction="none")
                st_loss = st_loss + pos_weight * (p_bce * w_pos).sum() / w_pos.sum().clamp_min(1.0)
                pos_means.append(float(g[pos_m].mean().detach()))
            if neg_m.any():
                st_loss = st_loss + F.binary_cross_entropy_with_logits(z[neg_m], torch.zeros_like(z[neg_m]))
                neg_means.append(float(g[neg_m].mean().detach()))
            losses.append(st_loss)
    if not losses:
        return torch.zeros((), device=device or "cpu", dtype=torch.float32), {"g_pos": 0.0, "g_neg": 0.0}
    total = sum(losses) / len(losses)
    return total, {
        "g_pos": sum(pos_means) / len(pos_means) if pos_means else -1.0,
        "g_neg": sum(neg_means) / len(neg_means) if neg_means else -1.0,
    }


def train_arm(
    runner: VLMRunner,
    arm_name: str,
    train_records: list[dict],
    out_dir: Path,
    explicit_target_layers: list[int] | None = None,
    epochs: int = 3,
    lr: float = 2e-4,
    lora_r: int = 16,
    focus_weight: float = 8.0,
    kl_weight: float = 0.3,
    anchor_kl_weight: float = 0.35,
    margin_weight: float = 0.5,
    margin_beta: float = 0.5,
    lens_weight: float = 0.5,
    lens_margin: float = 1.5,
    gate_weight: float = 0.5,
    gate_bottleneck: int = 64,
    grad_accum: int = 8,
    seed: int = 20261228,
) -> dict:
    t0 = time.time()
    rng = random.Random(seed)
    torch.manual_seed(seed)

    layer_subset = runner.resolve_arm_layers(arm_name, explicit_target_layers, seed=seed)
    mlp_subset = runner.resolve_arm_mlp_layers(arm_name)
    chosen_layers, targets = runner.attach_lora(layer_subset, lora_r=lora_r, mlp_layer_subset=mlp_subset)

    use_kl = arm_name != "hard_no_kl"
    is_crvc = arm_name.startswith("crvc_")
    use_crvc_margin = arm_name != "crvc_no_margin"
    use_mid_lens = arm_name in ("crvc_lens", "crvc_lens_mid") and lens_weight > 0.0
    use_vcgate = arm_name == "crvc_vcgate"
    eff_cf_kl = kl_weight if use_kl else 0.0
    eff_anc_kl = anchor_kl_weight if use_kl else 0.0

    # For VC-Gate: augment training pool with explicit heavy-blur normal EN/ZH sentences (g -> 0, kl_only)
    active_records = list(train_records)
    if use_vcgate:
        blur_rng = random.Random(seed + 909)
        oo_en = [r for r in train_records if r.get("kind") == "cf_en" and r.get("case") == "OO"]
        oo_zh = [r for r in train_records if r.get("kind") == "cf_zh" and r.get("case") in ("O", "OO")]
        blur_rng.shuffle(oo_en)
        blur_rng.shuffle(oo_zh)
        for src_r in oo_en[:60] + oo_zh[:30]:
            active_records.append(
                dict(
                    kind="blur_normal",
                    case="BLUR",
                    gt=src_r["gt"],
                    focus_words=[],
                    task="text",
                    font=src_r["font"],
                    font_size=src_r["font_size"],
                    wrap_width=src_r["wrap_width"],
                    degrade=True,
                )
            )

    vc_ctrl = None
    if use_vcgate:
        from ocr_mech.interventions.vc_gate import VCGateController, resolve_vcgate_stages

        all_attn_layers, _ = runner.discover_attn_layers()
        stages = resolve_vcgate_stages(runner.arch, all_attn_layers)
        hidden_size = int(runner.model.get_output_embeddings().weight.shape[1])
        vc_ctrl = VCGateController(hidden_size=hidden_size, stages=stages, bottleneck=gate_bottleneck).to(runner.device)
        vc_ctrl.train()
        n_hooked = vc_ctrl.attach(runner.model)
        print(f"[{arm_name}] Attached VCGateController: stages={[s['name'] for s in stages]} hooked_lora={n_hooked}", flush=True)

    lens_layer_idx = None
    lens_hook = None
    lens_norm_w = None
    lens_norm_eps = 1e-6
    lens_unembed_w = None
    mid_state: dict[str, object] = {"active": False, "hidden": None}
    if use_mid_lens:
        lens_layer_idx, layer_mod, norm_mod, lens_unembed_w = runner.resolve_lens_modules()
        lens_norm_w = norm_mod.weight
        lens_norm_eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))

        def _capture_mid(_mod, _inp, out):
            if mid_state["active"]:
                mid_state["hidden"] = out[0] if isinstance(out, tuple) else out

        lens_hook = layer_mod.register_forward_hook(_capture_mid)

    trainable_params = [p for p in runner.model.parameters() if p.requires_grad]
    gate_params = list(vc_ctrl.parameters()) if vc_ctrl is not None else []
    trainable = sum(p.numel() for p in trainable_params) + sum(p.numel() for p in gate_params)
    total = sum(p.numel() for p in runner.model.parameters()) + sum(p.numel() for p in gate_params)
    print(
        f"\n[{arm_name}] arch={runner.arch} attn_layers={chosen_layers} mlp_layers={mlp_subset} "
        f"lens_layer={lens_layer_idx} vcgate={use_vcgate} targets={len(targets)} | "
        f"trainable={trainable:,}/{total:,} ({100.0 * trainable / total:.3f}%) | "
        f"records={len(active_records)} x {epochs}ep | kl={use_kl}",
        flush=True,
    )

    param_groups = [{"params": trainable_params, "lr": lr, "weight_decay": 0.01}]
    if gate_params:
        # Gate MLP is tiny and trains smoothly with slightly higher LR
        param_groups.append({"params": gate_params, "lr": lr * 2.5, "weight_decay": 0.01})
    optimizer = torch.optim.AdamW(param_groups)
    total_opt_steps = max(1, (len(active_records) * epochs + grad_accum - 1) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(total_opt_steps * 0.08)), num_training_steps=total_opt_steps
    )

    runner.model.train()
    optimizer.zero_grad()
    step, opt_step, skipped = 0, 0, 0
    stats = {
        "focus_ce": [], "cf_ce": [], "cf_kl": [], "anc_kl": [],
        "margin": [], "lens": [], "lens_m": [], "cfrac": [],
        "g_pos": [], "g_neg": [], "g_blur": [],
    }

    try:
        for ep in range(1, epochs + 1):
            order = list(active_records)
            rng.shuffle(order)
            for rec in order:
                if rec["kind"] in ("cf_en", "cf_zh", "blur_normal"):
                    img = render_block(
                        rec["gt"],
                        rec["font"],
                        rec["font_size"],
                        rec["wrap_width"],
                        rng,
                        rec["degrade"],
                        heavy_blur=(rec["kind"] == "blur_normal"),
                    )
                elif rec["kind"] == "synth_formula":
                    img = render_formula_block(rec["latex"], rng, rec["degrade"])
                elif rec["kind"] == "synth_table":
                    img = render_table_block(
                        rec["headers"],
                        rec["rows"],
                        rec["font"],
                        rng,
                        rec["degrade"],
                        borderless=bool(rec.get("borderless", False)),
                    )
                else:
                    with Image.open(rec["image_path"]) as im:
                        img = im.convert("RGB")
                    if rec.get("bbox"):
                        x1, y1, x2, y2 = rec["bbox"]
                        w, h = img.size
                        pad = 4
                        box = (
                            max(0, int(round(x1)) - pad),
                            max(0, int(round(y1)) - pad),
                            min(w, int(round(x2)) + pad),
                            min(h, int(round(y2)) + pad),
                        )
                        if box[2] > box[0] + 2 and box[3] > box[1] + 2:
                            img = img.crop(box)
                    if rec["degrade"]:
                        img = degrade_real(img, rng)

                prompt = runner.get_prompt(rec.get("task", "text"), rec.get("prompt"))
                enc = runner.encode_train_example(img, prompt, rec["gt"])
                if enc is None:
                    skipped += 1
                    continue
                fwd_kwargs, prompt_len, full_ids, tgt = enc

                if use_kl:
                    mid_state["active"] = False
                    mid_state["hidden"] = None
                    if vc_ctrl is not None:
                        vc_ctrl.enabled = False
                        vc_ctrl.clear_state()
                    with torch.no_grad(), runner.model.disable_adapter():
                        ref_logits = runner.model(**fwd_kwargs, use_cache=False).logits[:, prompt_len - 1 : -1, :].float()
                        ref_lp = F.log_softmax(ref_logits, dim=-1)
                        ref_p = ref_lp.exp()
                else:
                    ref_lp, ref_p = None, None

                mid_state["active"] = use_mid_lens
                mid_state["hidden"] = None
                if vc_ctrl is not None:
                    vc_ctrl.enabled = True
                    vc_ctrl.clear_state()
                stu_logits = runner.model(**fwd_kwargs, use_cache=False).logits[:, prompt_len - 1 : -1, :].float()
                mid_state["active"] = False
                mid_h_slice = None
                if use_mid_lens and mid_state["hidden"] is not None:
                    mid_h_slice = mid_state["hidden"][:, prompt_len - 1 : -1, :]
                mid_state["hidden"] = None
                stu_lp = F.log_softmax(stu_logits, dim=-1)

                if is_crvc:
                    eq_list = rule_equivalence_mask(
                        runner.tok, full_ids[prompt_len:], task=rec.get("task", "text")
                    )
                    eq_mask = torch.tensor(eq_list, device=runner.device, dtype=torch.float32)
                    is_cf_rec = rec["kind"] in ("cf_en", "cf_zh")
                    is_blur_rec = rec["kind"] == "blur_normal"
                    # Normal/degraded real anchors & heavy-blur normal text act as pure forward-KL locks
                    # (and target g -> 0 under VC-Gate); sharp conflict records receive full CRVC credit.
                    is_kl_only_anchor = is_blur_rec or ((not is_cf_rec) and (rec.get("quadrant") != "Q1_faithful"))
                    eff_focus = max(focus_weight, 12.0) if (use_vcgate and is_cf_rec) else focus_weight
                    eff_margin = max(margin_weight, 0.8) if (use_vcgate and is_cf_rec) else margin_weight
                    eff_kl = min(eff_cf_kl, 0.2) if (use_vcgate and is_cf_rec) else eff_cf_kl
                    loss, info = compute_crvc_loss(
                        stu_lp,
                        ref_lp,
                        ref_p,
                        tgt,
                        eq_mask,
                        is_cf=is_cf_rec,
                        is_degraded=bool(rec.get("degrade", False)),
                        kl_only=is_kl_only_anchor,
                        focus_weight=eff_focus,
                        kl_weight=eff_kl,
                        anchor_kl_weight=eff_anc_kl,
                        margin_weight=eff_margin,
                        margin_beta=margin_beta,
                        use_margin=use_crvc_margin,
                        mid_hidden=mid_h_slice if use_mid_lens else None,
                        norm_weight=lens_norm_w,
                        norm_eps=lens_norm_eps,
                        unembed_weight=lens_unembed_w,
                        lens_weight=lens_weight if use_mid_lens else 0.0,
                        lens_margin=lens_margin,
                    )
                    if vc_ctrl is not None:
                        alpha_tok = None
                        if not is_kl_only_anchor:
                            with torch.no_grad():
                                ref_2d = ref_lp.reshape(-1, ref_lp.size(-1))
                                ref_p_2d = ref_p.reshape(-1, ref_p.size(-1))
                                tgt_1d = tgt.reshape(-1)
                                idx_t = torch.arange(tgt_1d.size(0), device=tgt_1d.device)
                                ref_gt = ref_2d[idx_t, tgt_1d]
                                ref_m = ref_2d.clone()
                                ref_m[idx_t, tgt_1d] = -1e9
                                ref_riv, _ = ref_m.max(dim=-1)
                                conf = torch.sigmoid((ref_riv - ref_gt) + 1.0)
                                ent = -(ref_p_2d * ref_2d.clamp_min(-50.0)).sum(dim=-1)
                                sharp = (1.0 - ent / 4.0).clamp(0.25, 1.0)
                                alpha_tok = (eq_mask * sharp * conf).clamp(0.0, 1.0)
                        g_loss, g_info = compute_vcgate_loss(
                            vc_ctrl.get_gate_outputs(),
                            prompt_len=prompt_len,
                            alpha=alpha_tok,
                            is_kl_only=is_kl_only_anchor,
                        )
                        loss = loss + gate_weight * g_loss
                        if g_info["g_pos"] >= 0.0:
                            stats["g_pos"].append(g_info["g_pos"])
                        if g_info["g_neg"] >= 0.0:
                            if is_blur_rec:
                                stats["g_blur"].append(g_info["g_neg"])
                            else:
                                stats["g_neg"].append(g_info["g_neg"])
                    if is_cf_rec:
                        stats["cf_ce"].append(info["ce"])
                        stats["cf_kl"].append(info["kl"])
                    else:
                        stats["anc_kl"].append(info["kl"])
                    if not is_kl_only_anchor:
                        stats["margin"].append(info["margin"])
                        stats["cfrac"].append(info["conflict_frac"])
                        if use_mid_lens and info["lens"] > 0.0:
                            stats["lens"].append(info["lens"])
                            stats["lens_m"].append(info["lens_m"])
                else:
                    ce_tok = F.nll_loss(stu_lp.reshape(-1, stu_lp.size(-1)), tgt.reshape(-1), reduction="none")
                    kl_tok = (
                        (ref_p * (ref_lp - stu_lp)).sum(dim=-1).reshape(-1)
                        if use_kl
                        else torch.zeros_like(ce_tok)
                    )

                    if rec["kind"] in ("cf_en", "cf_zh"):
                        w_list = token_weight_mask(
                            runner.tok, full_ids[prompt_len:], rec.get("focus_words", []), focus_weight=focus_weight
                        )
                        w = torch.tensor(w_list, device=runner.device, dtype=torch.float32)
                        is_focus = w > 1.01
                        non_focus = (~is_focus).float()
                        ce_loss = (ce_tok * w).sum() / w.sum().clamp_min(1.0)
                        kl_loss = (kl_tok * non_focus).sum() / non_focus.sum().clamp_min(1.0)
                        loss = ce_loss + eff_cf_kl * kl_loss
                        if is_focus.any():
                            stats["focus_ce"].append(float(ce_tok[is_focus].mean().detach()))
                        stats["cf_ce"].append(float(ce_loss.detach()))
                        stats["cf_kl"].append(float(kl_loss.detach()))
                    else:
                        loss = 0.25 * ce_tok.mean() + eff_anc_kl * kl_tok.mean()
                        stats["anc_kl"].append(float(kl_tok.mean().detach()))

                (loss / grad_accum).backward()
                mid_h_slice = None
                if vc_ctrl is not None:
                    vc_ctrl.clear_state()
                step += 1
                if step % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params + gate_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    opt_step += 1
                    if opt_step % 30 == 0 or opt_step == 1:
                        avg = lambda xs: sum(xs[-60:]) / max(len(xs[-60:]), 1)
                        extra = (
                            f" margin={avg(stats['margin']):.3f} cfrac={avg(stats['cfrac']):.3f}"
                            + (f" lens={avg(stats['lens']):.3f}(M={avg(stats['lens_m']):+.2f})" if use_mid_lens else "")
                            + (f" g_pos={avg(stats['g_pos']):.2f} g_neg={avg(stats['g_neg']):.2f} g_blur={avg(stats['g_blur']):.2f}" if use_vcgate else "")
                            if is_crvc
                            else f" focus_ce={avg(stats['focus_ce']):.3f}"
                        )
                        print(
                            f"  [{arm_name}] ep={ep} opt={opt_step}/{total_opt_steps} ({time.time()-t0:.1f}s) |"
                            f"{extra} cf_ce={avg(stats['cf_ce']):.3f} "
                            f"cf_kl={avg(stats['cf_kl']):.3f} anc_kl={avg(stats['anc_kl']):.3f} skip={skipped}",
                            flush=True,
                        )
    finally:
        if lens_hook is not None:
            lens_hook.remove()

    if step % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(trainable_params + gate_params, 1.0)
        optimizer.step()
        optimizer.zero_grad()

    adapter_dir = out_dir / arm_name / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    runner.model.save_pretrained(adapter_dir)
    if vc_ctrl is not None:
        vc_ctrl.save_pretrained(adapter_dir)
        vc_ctrl.eval().requires_grad_(False)
        runner.vc_gate = vc_ctrl
    train_sec = round(time.time() - t0, 1)
    print(f"[{arm_name}] Training done in {train_sec}s (skipped={skipped}) -> {adapter_dir}", flush=True)

    if vc_ctrl is None:
        runner.merge_and_unload()
    else:
        runner.model.eval().requires_grad_(False)
    del optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    return dict(
        arm=arm_name,
        arch=runner.arch,
        layers=chosen_layers,
        trainable_params=trainable,
        total_params=total,
        trainable_pct=round(100.0 * trainable / total, 4),
        train_sec=train_sec,
        skipped=skipped,
        adapter_dir=str(adapter_dir),
    )


# ---------------------------------------------------------------------------
# 6. Metrics & Resumable Large-Scale Evaluation
# ---------------------------------------------------------------------------

def norm_text_eval(s: str) -> str:
    s = re.sub(r"\\[\(\)\[\]]|\$\$|\$", "", s or "")
    return re.sub(r"\s+", " ", s).strip()


def norm_formula_eval(s: str) -> str:
    s = re.sub(r"\\\[|\\\]|\$\$|\$|\\left|\\right|\\displaystyle|\\,|\\;|\\:|\\!|\\quad|\\qquad|\s+", "", s or "")
    s = s.replace("\\begin{aligned}", "\\begin{array}").replace("\\end{aligned}", "\\end{array}")
    s = re.sub(r"\\begin\{array\}\{[^}]*\}", "\\begin{array}", s)
    return s


def edit_ratio(gt: str, pred: str) -> float:
    """Exact normalized Levenshtein edit distance: dist(gt, pred) / max(len(gt), len(pred))."""
    if not gt and not pred:
        return 0.0
    return levenshtein_distance(gt, pred) / max(len(gt), len(pred))


def exact_cer(gt: str, pred: str) -> float:
    a, b = re.sub(r"\s+", "", gt or ""), re.sub(r"\s+", "", pred or "")
    if not a:
        return 0.0 if not b else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1] / len(a)


def _load_existing_preds(pred_file: Path) -> dict[str, dict]:
    done = {}
    if pred_file.exists():
        for line in pred_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "sample_id" in row:
                done[row["sample_id"]] = row
    return done


def _run_suite_resumable(
    runner: VLMRunner,
    bench_root: Path,
    records: list[dict],
    pred_file: Path,
    default_max_new: dict[str, int],
    shard_idx: int = 0,
    num_shards: int = 1,
    log_tag: str = "",
) -> list[dict]:
    pred_file.parent.mkdir(parents=True, exist_ok=True)
    if num_shards > 1:
        pred_file = pred_file.with_name(f"{pred_file.stem}.shard{shard_idx}of{num_shards}{pred_file.suffix}")
    existing = _load_existing_preds(pred_file)

    my_records = [r for i, r in enumerate(records) if i % num_shards == shard_idx]
    pending = [r for r in my_records if r.get("sample_id", r["image"]) not in existing]
    if existing:
        print(f"  [{log_tag}] Resuming: {len(existing)}/{len(my_records)} already done, {len(pending)} remaining", flush=True)

    t0 = time.time()
    with pred_file.open("a", encoding="utf-8") as fh:
        for i, r in enumerate(pending, 1):
            sid = r.get("sample_id", r["image"])
            task = r.get("task", "text")
            lim = default_max_new.get(task, 512)
            prompt = runner.get_prompt(task, r.get("prompt"))
            with Image.open((bench_root / r["image"]).resolve()) as im:
                pred = runner.generate_one(im.convert("RGB"), prompt, lim)
            row = {"sample_id": sid, "task": task, "quadrant": r.get("quadrant"), "pred": pred}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            existing[sid] = row
            if i % 50 == 0 or i == len(pending):
                print(f"  [{log_tag}] {i}/{len(pending)} new ({time.time()-t0:.1f}s)", flush=True)

    return [existing[r.get("sample_id", r["image"])] for r in my_records]


def evaluate_arm(
    arm_name: str,
    runner: VLMRunner,
    bench_root: Path,
    eval_suites: dict[str, list[dict]],
    out_dir: Path,
    eval_mode: str = "pilot",
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict:
    t0 = time.time()
    pred_dir = out_dir / arm_name / f"eval_{eval_mode}"
    limits = {"text": 512, "formula": 512, "table": 2048, "document": 2048}
    res: dict = {"arm": arm_name, "arch": runner.arch, "eval_mode": eval_mode}
    if num_shards > 1:
        res["shard"] = f"{shard_idx}/{num_shards}"

    # 1. CHAOS-Bench held-out
    if eval_suites.get("chaos"):
        recs = [r for i, r in enumerate(eval_suites["chaos"]) if i % num_shards == shard_idx]
        preds = _run_suite_resumable(
            runner, bench_root, eval_suites["chaos"], pred_dir / "chaos.jsonl", limits, shard_idx, num_shards, f"{arm_name}/chaos"
        )
        hits, tot, eds = 0, 0, []
        for r, p in zip(recs, preds):
            pred = p["pred"]
            for sp in r.get("spans", []):
                vis = sp.get("visible")
                if vis:
                    tot += 1
                    if vis in pred:
                        hits += 1
            if r.get("gt"):
                eds.append(edit_ratio(norm_text_eval(r["gt"]), norm_text_eval(pred)))
        res["chaos_heldout"] = dict(
            n_blocks=len(recs),
            target_hits=hits,
            target_total=tot,
            target_recall_pct=round(100.0 * hits / max(tot, 1), 2),
            mean_edit_pct=round(100.0 * sum(eds) / max(len(eds), 1), 3),
        )

    # 2. VisCGEC held-out (`server_vis` and/or `viscgec_full`)
    for vkey in ("server_vis", "viscgec_full"):
        if not eval_suites.get(vkey):
            continue
        recs = [r for i, r in enumerate(eval_suites[vkey]) if i % num_shards == shard_idx]
        preds = _run_suite_resumable(
            runner, bench_root, eval_suites[vkey], pred_dir / f"{vkey}.jsonl",
            {"text": 256}, shard_idx, num_shards, f"{arm_name}/{vkey}"
        )
        f_hits, f_tot, f_cer, n_cer = 0, 0, [], []
        f_counts, n_counts = [], []
        for r, p in zip(recs, preds):
            c = exact_cer(r["gt"], p["pred"])
            lc = vis_line_counts(r["gt"], p["pred"])
            if r.get("quadrant") == "Q1_faithful":
                f_cer.append(c)
                f_counts.append(lc)
                for sp in r.get("spans", []):
                    vis = sp.get("visible")
                    if vis:
                        f_tot += 1
                        if vis in p["pred"]:
                            f_hits += 1
            else:
                n_cer.append(c)
                n_counts.append(lc)
        f_sum = vis_line_summary(VIS_DS, f_counts) if f_counts else {"cer": 0.0}
        n_sum = vis_line_summary(VIS_DS, n_counts) if n_counts else {"cer": 0.0}
        all_sum = vis_line_summary(VIS_DS, f_counts + n_counts) if (f_counts or n_counts) else {"cer": 0.0, "f1": 0.0}
        res[f"{vkey}_heldout"] = dict(
            n_faithful=len(f_cer),
            faithful_target_hits=f_hits,
            faithful_target_total=f_tot,
            faithful_recall_pct=round(100.0 * f_hits / max(f_tot, 1), 2),
            faithful_cer_pct=round(100.0 * sum(f_cer) / max(len(f_cer), 1), 3),
            faithful_corpus_cer_pct=round(100.0 * f_sum["cer"], 3),
            n_normal=len(n_cer),
            normal_cer_pct=round(100.0 * sum(n_cer) / max(len(n_cer), 1), 3),
            normal_corpus_cer_pct=round(100.0 * n_sum["cer"], 3),
            overall_corpus_cer_pct=round(100.0 * all_sum["cer"], 3),
            overall_char_f1_pct=round(100.0 * all_sum["f1"], 3),
        )

    # 3 & 4. OmniDocBench Clear & Real5 Degraded (Text / Formula / Table — aligned Levenshtein + page avg)
    for tag in ("omnidoc_clear", "real5_degraded"):
        if not eval_suites.get(tag):
            continue
        recs = [r for i, r in enumerate(eval_suites[tag]) if i % num_shards == shard_idx]
        preds = _run_suite_resumable(
            runner, bench_root, eval_suites[tag], pred_dir / f"{tag}.jsonl", limits, shard_idx, num_shards, f"{arm_name}/{tag}"
        )
        t_ed, f_ed, tbl_teds, tbl_teds_s = [], [], [], []
        t_pages: dict = {}
        f_pages: dict = {}
        for r, p in zip(recs, preds):
            task = r["task"]
            pred = p["pred"]
            pg = omni_page_id(r)
            if task == "text":
                err, denom = omni_edit_counts("text", r["gt"], pred)
                t_ed.append(err / max(denom, 1))
                acc = t_pages.setdefault(pg, [0, 0])
                acc[0] += err
                acc[1] += denom
            elif task == "formula":
                err, denom = omni_edit_counts("formula", r["gt"], pred)
                f_ed.append(err / max(denom, 1))
                acc = f_pages.setdefault(pg, [0, 0])
                acc[0] += err
                acc[1] += denom
            elif task == "table":
                td, tds = compute_teds(r["gt"], pred)
                tbl_teds.append(td)
                tbl_teds_s.append(tds)
        t_pg_vals = [e / d for e, d in t_pages.values() if d]
        f_pg_vals = [e / d for e, d in f_pages.values() if d]
        res[tag] = dict(
            n_text=len(t_ed),
            n_formula=len(f_ed),
            n_table=len(tbl_teds),
            text_edit_pct=round(100.0 * sum(t_pg_vals) / max(len(t_pg_vals), 1), 3),
            text_edit_block_pct=round(100.0 * sum(t_ed) / max(len(t_ed), 1), 3),
            formula_edit_pct=round(100.0 * sum(f_pg_vals) / max(len(f_pg_vals), 1), 3),
            formula_edit_block_pct=round(100.0 * sum(f_ed) / max(len(f_ed), 1), 3),
            table_teds_pct=round(100.0 * sum(tbl_teds) / max(len(tbl_teds), 1), 2),
            table_teds_s_pct=round(100.0 * sum(tbl_teds_s) / max(len(tbl_teds_s), 1), 2),
        )

    res["eval_sec"] = round(time.time() - t0, 1)
    print(f"\n=== EVAL {arm_name} ({eval_mode}, {res['eval_sec']}s) ===", flush=True)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return res


# ---------------------------------------------------------------------------
# 7. CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", default=None, help="Local path or HF model ID (or use $OCR_MODEL_*)")
    ap.add_argument("--arch", default="auto", choices=["auto", "paddle", "ovis", "oxr"])
    ap.add_argument("--bench-root", default=os.environ.get("OCR_BENCH_ROOT", "data/benchmarks"))
    ap.add_argument("--output", default="runs/track1_exp")
    ap.add_argument(
        "--arms",
        default="baseline,hard_targeted,hard_full",
        help="Comma-separated arms: baseline,hard_targeted,hard_full,hard_early,hard_random,hard_no_kl,easy_full,crvc_targeted,crvc_midlate,crvc_circuit,crvc_circuit_mid,crvc_lens,crvc_lens_mid,crvc_vcgate,crvc_full,crvc_no_margin",
    )
    ap.add_argument("--target-layers", default="", help="Optional explicit comma-separated layer indices for hard_targeted")
    ap.add_argument("--eval-mode", default="pilot", choices=["pilot", "full"])
    ap.add_argument("--eval-shard", default="0/1", help="Optional shard k/N for multi-GPU parallel eval")
    ap.add_argument("--baseline-json", default="", help="Optional existing baseline_eval.json to reuse")
    ap.add_argument("--adapter-path", default="", help="Skip training and evaluate this saved LoRA adapter")
    ap.add_argument("--skip-eval", action="store_true", help="Train and save LoRA adapters only")
    ap.add_argument("--n-en-pairs", type=int, default=180)
    ap.add_argument("--n-real-anchor", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--focus-weight", type=float, default=8.0)
    ap.add_argument("--kl-weight", type=float, default=0.3)
    ap.add_argument("--anchor-kl-weight", type=float, default=0.35)
    ap.add_argument("--margin-weight", type=float, default=0.5)
    ap.add_argument("--margin-beta", type=float, default=0.5)
    ap.add_argument("--lens-weight", type=float, default=0.5)
    ap.add_argument("--lens-margin", type=float, default=1.5)
    ap.add_argument("--gate-weight", type=float, default=0.5)
    ap.add_argument("--gate-bottleneck", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--font-dir", default="", help="Optional extra directory to scan for TTF/OTF/TTC fonts")
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    shard_idx, num_shards = (int(x) for x in args.eval_shard.split("/"))
    assert 0 <= shard_idx < num_shards, f"Invalid --eval-shard {args.eval_shard}"

    bench_root = Path(args.bench_root)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    arch = infer_arch(args.model_path or "", args.arch)
    model_path = resolve_model_path(args.model_path, arch)
    explicit_layers = [int(x) for x in args.target_layers.split(",") if x.strip()] or None

    eval_suites, forbidden = select_eval_suites(bench_root, eval_mode=args.eval_mode, seed=args.seed)
    print(
        f"Track 1 Config | arch={arch} model={model_path} | eval_mode={args.eval_mode} | "
        f"suites={{ {', '.join(f'{k}:{len(v)}' for k, v in eval_suites.items())} }} | "
        f"forbidden_words={len(forbidden)}",
        flush=True,
    )

    en_fonts, zh_font = discover_fonts(Path(args.font_dir) if args.font_dir else None)
    print(f"Fonts ready | en={len(en_fonts)} ({[Path(f).name for f in en_fonts]}) | zh={zh_font}", flush=True)

    summary_path = out_dir / f"summary_{args.eval_mode}.json"
    all_res = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    if args.baseline_json and Path(args.baseline_json).exists():
        all_res["baseline"] = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
        print(f"Loaded reusable baseline from {args.baseline_json}", flush=True)

    # Evaluate an existing adapter directly if --adapter-path is provided
    if args.adapter_path:
        arm_name = Path(args.adapter_path).parent.name or "custom_adapter"
        runner = VLMRunner(model_path, arch, device=args.device)
        runner.load_and_merge_adapter(Path(args.adapter_path))
        all_res[arm_name] = evaluate_arm(
            arm_name, runner, bench_root, eval_suites, out_dir,
            eval_mode=args.eval_mode, shard_idx=shard_idx, num_shards=num_shards,
        )
        summary_path.write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    train_cache: dict[str, list[dict]] = {}

    for arm in arms:
        if arm == "baseline" and "baseline" in all_res and args.baseline_json:
            print("[baseline] Already loaded from --baseline-json, skipping.", flush=True)
            continue

        runner = VLMRunner(model_path, arch, device=args.device)
        train_meta = None

        if arm != "baseline":
            diff = "easy" if arm == "easy_full" else "hard"
            if diff not in train_cache:
                train_cache[diff] = build_training_dataset(
                    bench_root,
                    forbidden,
                    en_fonts,
                    zh_font,
                    difficulty=diff,
                    n_en_pairs=args.n_en_pairs,
                    n_real_anchor=args.n_real_anchor,
                    seed=args.seed,
                )
            train_meta = train_arm(
                runner,
                arm_name=arm,
                train_records=train_cache[diff],
                out_dir=out_dir,
                explicit_target_layers=explicit_layers,
                epochs=args.epochs,
                lr=args.lr,
                lora_r=args.lora_r,
                focus_weight=args.focus_weight,
                kl_weight=args.kl_weight,
                anchor_kl_weight=args.anchor_kl_weight,
                margin_weight=args.margin_weight,
                margin_beta=args.margin_beta,
                lens_weight=args.lens_weight,
                lens_margin=args.lens_margin,
                gate_weight=args.gate_weight,
                gate_bottleneck=args.gate_bottleneck,
                grad_accum=args.grad_accum,
                seed=args.seed,
            )

        if not args.skip_eval:
            ev = evaluate_arm(
                arm, runner, bench_root, eval_suites, out_dir,
                eval_mode=args.eval_mode, shard_idx=shard_idx, num_shards=num_shards,
            )
            if train_meta:
                ev["train"] = train_meta
            suffix = f"_shard{shard_idx}of{num_shards}" if num_shards > 1 else ""
            arm_eval_path = out_dir / f"{arm}_eval_{args.eval_mode}{suffix}.json"
            arm_eval_path.write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
            # Rebuild summary from all completed arm JSONs so parallel multi-GPU processes never clobber each other
            merged_summary = dict(all_res)
            for p in sorted(out_dir.glob(f"*_eval_{args.eval_mode}.json")):
                row = json.loads(p.read_text(encoding="utf-8"))
                merged_summary[row.get("arm", p.stem)] = row
            merged_summary[arm] = ev
            tmp_sum = summary_path.with_suffix(".json.tmp")
            tmp_sum.write_text(json.dumps(merged_summary, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_sum.replace(summary_path)
            all_res = merged_summary
        elif train_meta:
            all_res[arm] = {"train": train_meta}
            summary_path.write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")

        del runner
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nALL DONE -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
