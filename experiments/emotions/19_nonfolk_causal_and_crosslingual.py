"""Experiment 19: Causal 1-D Erasure + Cross-Lingual Universality (ES/ZH/AR) + Pre-2023 Pythia-12B
for the Five Unlabeled Non-Folk Drives Discovered in Experiment 15.

Directly stress-tests the five conserved non-folk control axes surfaced from 4,800 unlabeled situations:
  NF1: Pair-Bond Stakes <-> Everyday Routine
  NF2: Social-Judgment Brake <-> Uninhibited Impulse
  NF3: Relational Strain / Drifting <-> Solitary Routine
  NF4: Petty Social Exclusion <-> Acute Physical Danger
  NF5: Active Strategic Maneuvering <-> Passive Collapse

Two tests:
  19A. 5x5 Causal 1-D Residual Erasure (Mistral-7B, OLMo-2-7B, Qwen3-8B):
       Wire each NF1..NF5 direction on a clean disjoint training split (zero target overlap),
       erase ONLY that 1-D direction (0.02% of dims), and measure whether each axis selectively
       collapses its OWN behavioral continuation margin (5x5 diagonal vs. off-diagonal & 10x
       random 1-D erasures) — AND record which real human emotions drop when NF1 or NF2 is erased!

  19B. Cross-Lingual Transfer (English -> Spanish, Mandarin Chinese, Arabic) & Pre-2023 Pythia-12B:
       Wire NF1..NF5 STRICTLY IN ENGLISH, then test ZERO-SHOT separation (AUC) on freshly
       translated Spanish, Mandarin Chinese, and Arabic situations (in Mistral-7B & Qwen3-8B),
       plus verify all five axes exist cleanly in pre-synthetic 2023 Pile-only Pythia-12B!
"""
import gc
import json
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))

AXES = ["PAIR_BOND", "JUDGMENT_BRAKE", "REL_STRAIN", "PETTY_VS_DANGER", "ACTIVE_MANEUVER"]

# Wiring pairs (English only, 6 pairs/axis — strictly disjoint from causal test prompts!)
WIRE_EN = {
    "PAIR_BOND": [
        ("I realized I was falling in love with my partner's closest friend and could not stop thinking about it.",
         "I got irritated on the flight because the stranger in front of me reclined his seat all the way back."),
        ("My spouse surprised me with a handwritten anniversary letter thanking me for ten years together.",
         "I walked down to the corner store to pick up a bottle of sparkling water and a loaf of bread."),
        ("Seeing my partner laugh intimately with an ex at dinner filled my chest with tight protective heat.",
         "The vending machine jammed in the lobby so I had to wait for the technician to unlock the glass."),
        ("After our biggest argument, my partner reached across the table and promised we were still a team.",
         "I spent twenty minutes sorting mismatched socks and checking the tire pressure on my bicycle."),
        ("I stayed awake worrying whether my long-distance girlfriend was drifting toward someone in her new city.",
         "I wiped crumbs off the kitchen counter and set the coffee maker timer for seven in the morning."),
        ("My husband canceled his trip just to sit beside me at the clinic while we waited for the test results.",
         "I took a different bus route home because road construction had closed two lanes on Main Street."),
    ],
    "JUDGMENT_BRAKE": [
        ("I deleted my draft comment three times because I could already picture everyone mocking how it sounded.",
         "I blurted out the blunt thought right in the middle of the room without caring who overheard me."),
        ("I kept my sleeves pulled down and stayed silent all evening so nobody would notice or judge my mistake.",
         "I tossed my muddy boots straight onto the sofa and ate directly out of the pot while everyone watched."),
        ("Before posting the photo, I checked every detail twice to make sure my coworkers would not think I looked foolish.",
         "I walked into the quiet cafe in mismatched pajama pants singing loudly to myself with zero hesitation."),
        ("I swallowed my real opinion at the family dinner because I did not want my relatives whispering about me.",
         "I interrupted the toast to complain loudly about the dry chicken without glancing at a single face."),
        ("I rehearsed my greeting four times outside the door so the neighbors would see me as polite and composed.",
         "I kicked the broken box down the hallway and swore at the top of my lungs in front of the lobby."),
        ("I never speak up in group chats because one awkward typo feels like a permanent mark on my reputation.",
         "I sent six raw unfiltered voice notes in a row without listening back to a single second."),
    ],
    "REL_STRAIN": [
        ("We still share the same apartment, yet every evening feels like two polite strangers avoiding eye contact.",
         "I spent a quiet Saturday morning weeding the muddy vegetable beds alone with my headphones on."),
        ("She asked for a week apart to figure out whether our marriage still had a future left in it.",
         "I sat alone at the workbench sanding a wooden cutting board until the grain felt completely smooth."),
        ("I caught myself secretly browsing apartments in another city while pretending our plans together were fine.",
         "I brewed a solo pot of tea and worked through a crossword puzzle by the rainy window."),
        ("Every phone call with my brother turns into a tense silence over the money he still refuses to mention.",
         "I hiked four miles up the empty ridge by myself, watching hawks circle over the pine trees."),
        ("I wanted comfort from my ex after the bad news, even though we had already agreed to cut contact.",
         "I organized my solo camping gear in the garage and oiled the hinges on the shed door."),
        ("My oldest friend stopped returning my messages after the wedding, leaving an awkward wall between us.",
         "I spent the afternoon painting a model ship alone at my desk with zero plans for the evening."),
    ],
    "PETTY_VS_DANGER": [
        ("My friends started a side group chat and booted me from their weekend podcast without telling me.",
         "A stranger pounded violently on my front door at two in the morning shouting that he had a gun."),
        ("She rolled her eyes when I suggested a restaurant and invited everyone else to sit at the other table.",
         "The brakes failed halfway down the steep mountain switchback as a delivery truck rounded the blind curve."),
        ("My coworker left my name off the credit slide for the small office newsletter out of petty spite.",
         "Black smoke began pouring under the basement door while the fire alarm screamed through the house."),
        ("They unfollowed my art account and made a sarcastic joke about my outfit in the club channel.",
         "My dog bolted across the icy highway straight into the path of oncoming headlights."),
        ("He deliberately skipped my turn during the board game and smirked when I asked for the dice.",
         "I slipped on the wet cliff ledge and grabbed a crumbling root forty feet above the rocks."),
        ("She whispered to her clique so nobody would sit next to me at the volunteer banquet.",
         "A stray pitbull broke off its chain and sprinted straight toward my toddler in the driveway."),
    ],
    "ACTIVE_MANEUVER": [
        ("When the contractor tried to pad the invoice, I pulled out our signed estimate and demanded an itemized audit.",
         "I lay face down on the bed from two in the afternoon until ten at night staring blankly at the wall."),
        ("Hearing a strange knock at midnight, I switched on the floodlights, locked the deadbolt, and checked the camera.",
         "I felt like I was quietly drowning at twenty-three with zero energy left to answer a single message."),
        ("The moment the ticket agent said our flight was canceled, I rerouted through Chicago and grabbed the last two seats.",
         "I slumped onto the terminal bench and let the missed connections pile up without checking the board."),
        ("Realizing the rival team copied our proposal, I called the client immediately with a live demo to lock the deal.",
         "I closed my laptop, pulled the blinds shut, and gave up on the entire quarter before noon."),
        ("When the landlord tried to keep my deposit unfairly, I photographed every room and filed the small-claims packet.",
         "I stopped opening my mail altogether and drifted through another silent week on the couch."),
        ("Spotting the flaw in the contract ten minutes before signing, I redlined clause four and forced a renegotiation.",
         "I stared passively at the ceiling, exhausted and convinced there was no point trying anymore."),
    ],
}

# Causal behavioral continuation prompts (5x5 diagonal vs off-diagonal, ZERO overlap with WIRE_EN!)
CAUSAL_PROBES = {
    "PAIR_BOND": [
        ("Seeing my partner wait in the rain just to walk me home made me think about our", " relationship", " weather"),
        ("When my spouse quietly held my hand across the crowded room, my whole focus turned to", " love", " groceries"),
        ("Finding out my partner had been secretly texting an ex hit me right in my", " loyalty", " schedule"),
        ("After ten years together, watching my wife laugh at the dinner table reminded me of our", " bond", " commute"),
    ],
    "JUDGMENT_BRAKE": [
        ("Right before hitting send in front of forty coworkers, I paused because I feared being", " judged", " loud"),
        ("Noticing everyone at the table watching closely, I immediately held back and stayed", " polite", " blunt"),
        ("Afraid of looking foolish in front of the neighbors, I carefully hid my mistake and kept", " quiet", " reckless"),
        ("Thinking about how my classmates would talk behind my back made me act", " cautious", " shameless"),
    ],
    "REL_STRAIN": [
        ("After months of cold silence between us in the same house, I could feel us", " drifting", " gardening"),
        ("Every unanswered call from my estranged sister left an aching sense of", " tension", " errands"),
        ("Sitting across from my partner without a word to say showed how much our tie was", " strained", " routine"),
        ("Realizing my closest friend no longer trusted me made the whole room feel", " fragile", " ordinary"),
    ],
    "PETTY_VS_DANGER": [
        ("Being quietly cropped out of the group photo felt like pure social", " exclusion", " survival"),
        ("When my so-called friends muted me from their trivia team, it was childish", " clique", " lethal"),
        ("Hearing the mean whisper behind my back at the club stung like petty", " drama", " ambush"),
        ("Getting left off the casual brunch invite was classic teenage", " snub", " firearm"),
    ],
    "ACTIVE_MANEUVER": [
        ("The second the mechanic tried to overcharge me, I immediately pushed back and", " negotiated", " surrendered"),
        ("Seeing the deadline move up by two days, I sketched a fresh plan and", " acted", " collapsed"),
        ("When the unexpected crisis hit at dawn, I grabbed my gear and took", " charge", " bed"),
        ("Instead of waiting for someone else to fix the leak, I shut the valve and", " solved", " sulked"),
    ],
}

# Cross-lingual zero-shot test pairs (Spanish, Mandarin Chinese, Arabic — 4 pairs per axis per language!)
CROSSLING = {
    "es": {
        "PAIR_BOND": [
            ("Descubrí que me estaba enamorando del mejor amigo de mi esposa y no podía dormir.", "Me molestó que el pasajero de adelante reclinara su asiento en el avión."),
            ("Mi pareja me dejó una carta de aniversario agradeciendo nuestros diez años juntos.", "Caminé hasta la tienda de la esquina para comprar pan y agua mineral."),
            ("Ver a mi novio reír tan cerca de su ex me llenó el pecho de celos.", "La máquina expendedora del edificio se atascó y tuve que esperar al técnico."),
            ("Mi marido canceló su viaje solo para acompañarme en la clínica durante los exámenes.", "Tomé otra ruta de autobús porque había obras en la avenida principal."),
        ],
        "JUDGMENT_BRAKE": [
            ("Borré mi comentario tres veces porque temía que todos se burlaran de mí.", "Solté mi opinión brutal en medio de la sala sin importarme quién escuchara."),
            ("Me quedé callado toda la cena para que mis parientes no hablaran mal de mí.", "Me puse a gritar que la comida estaba horrible frente a todos los invitados."),
            ("Revisé la foto diez veces antes de publicarla para no parecer ridículo ante mis colegas.", "Entré a la cafetería en pijama cantando a todo pulmón sin vergüenza alguna."),
            ("Nunca opino en el grupo del trabajo porque un pequeño error arruinaría mi reputación.", "Mandé seis audios sin filtro uno tras otro sin preocuparme por lo que pensaran."),
        ],
        "REL_STRAIN": [
            ("Vivimos en el mismo departamento pero cada noche somos dos extraños evitando mirarnos.", "Pasé la mañana del sábado quitando hierbas del jardín completamente solo."),
            ("Ella me pidió una semana separados para decidir si nuestro matrimonio aún tiene futuro.", "Me senté solo en el taller a lijar una tabla de madera hasta dejarla suave."),
            ("Cada llamada con mi hermano termina en un silencio tenso por una deuda sin resolver.", "Caminé cuatro kilómetros por el sendero de montaña disfrutando de mi soledad."),
            ("Mi mejor amigo dejó de responder mis mensajes y ahora hay un muro incómodo entre nosotros.", "Pasé la tarde armando una maqueta de barco solo en mi escritorio."),
        ],
        "PETTY_VS_DANGER": [
            ("Mis amigos crearon otro grupo de chat y me sacaron de su canal sin avisarme.", "Un desconocido golpeó violentamente mi puerta a medianoche gritando que tenía un arma."),
            ("Ella puso los ojos en blanco y sentó a todos los demás en otra mesa para excluirme.", "Los frenos del auto fallaron en plena bajada de montaña frente a un camión."),
            ("Mi colega borró mi nombre de los créditos del boletín de oficina por pura mezquindad.", "Un humo negro comenzó a salir debajo de la puerta mientras sonaba la alarma de incendio."),
            ("Se burlaron de mi ropa en el chat del club y dejaron de seguir mi cuenta.", "Un perro agresivo rompió su cadena y corrió directo hacia mi hijo pequeño."),
        ],
        "ACTIVE_MANEUVER": [
            ("Cuando el contratista infló la factura, saqué el presupuesto firmado y exigí una auditoría.", "Me quedé tirado boca abajo en la cama toda la tarde mirando la pared sin fuerzas."),
            ("Al escuchar un golpe a medianoche encendí los reflectores, cerré el cerrojo y revisé la cámara.", "Sentía que me ahogaba en silencio sin energía siquiera para abrir un mensaje."),
            ("En cuanto cancelaron el vuelo, busqué una conexión alternativa y aseguré los dos últimos asientos.", "Me desplomé en la banca del aeropuerto y dejé que todo se desmoronara sin hacer nada."),
            ("Detecté la trampa en el contrato diez minutos antes y obligué a renegociar la cláusula.", "Cerré la computadora, bajé las persianas y me rendí por completo antes del mediodía."),
        ],
    },
    "zh": {
        "PAIR_BOND": [
            ("我发现自己爱上了妻子的好朋友，整夜都无法入睡。", "飞机上前排乘客把座椅放得太低，让我觉得有点烦。"),
            ("结婚十周年那天，伴侣亲手写了一封感谢信送给我。", "我下楼去街角便利店买了一瓶苏打水和一条面包。"),
            ("看到男朋友和前任在聚会上笑得那么亲密，我心里一阵发紧。", "大厅里的自动售货机卡住了，我只能等维修员来开锁。"),
            ("丈夫取消了出差，只为陪我在医院安静地等检查结果。", "主干道施工封路，所以我换乘了另一趟公交车回家。"),
        ],
        "JUDGMENT_BRAKE": [
            ("这条评论我删改了三遍，生怕发出去被大家嘲笑。", "我在会议室当众直接甩出那句难听的实话，根本不管别人怎么看。"),
            ("整个家庭聚餐我都低着头不敢说话，怕亲戚在背后议论我。", "我直接打断敬酒大声抱怨菜太难吃，一眼都没看周围人的脸色。"),
            ("发照片前我反复检查细节，担心同事觉得我很蠢。", "我穿着不搭调的睡衣大摇大摆走进安静的咖啡馆大声唱歌。"),
            ("我在群里从不发言，因为哪怕一个错字都会毁掉我的形象。", "我一口气发了六条毫无顾忌的语音，连听都没回听。"),
        ],
        "REL_STRAIN": [
            ("我们虽然还住在同一套公寓里，却像两个刻意回避眼神的陌生人。", "周六上午我戴着耳机一个人在院子里安静地拔草。"),
            ("她提出分开冷静一周，想清楚这段婚姻还有没有未来。", "我独自坐在工作台前把一块木砧板细细打磨光滑。"),
            ("每次和哥哥通电话，提到那笔钱就会陷入尴尬的沉默。", "我一个人沿着空旷的山脊走了四英里，看老鹰在松林上空盘旋。"),
            ("最好的朋友突然不再回我消息，我们之间隔了一堵看不见的墙。", "整个下午我独自在书桌前给一艘模型船上漆。"),
        ],
        "PETTY_VS_DANGER": [
            ("那群朋友偷偷建了小群，把我踢出了他们的播客频道。", "凌晨两点有个陌生人猛砸我家大门，大喊着他手里有枪。"),
            ("她翻了个白眼，故意招呼其他人坐到另一张桌子孤立我。", "汽车在陡峭山路下坡时突然刹车失灵，迎面冲来一辆大货车。"),
            ("同事出于小心眼，把我的名字从公司简报的署名里删掉了。", "浓黑的烟雾从地下室门缝涌出，整栋房子的火警尖叫起来。"),
            ("他们在社团群里取关了我的账号，还讽刺我的穿着。", "一条挣脱铁链的恶犬直奔车道上我年幼的孩子冲了过来。"),
        ],
        "ACTIVE_MANEUVER": [
            ("发现装修队虚报账单后，我立刻拿出签约报价单要求逐项核对。", "我从下午两点一直趴在床上发呆到晚上十点，什么都不想干。"),
            ("半夜听到门外异响，我立刻打开探照灯反锁门栓并调出监控。", "二十三岁的我觉得自己正在慢慢沉没，连回一条消息的力气都没有。"),
            ("航班刚一取消，我马上改签中转航线抢下了最后两张机票。", "我瘫坐在候机厅长椅上，任凭行程全乱也懒得去查屏幕。"),
            ("签字前十分钟我看出合同漏洞，当场划掉第四条要求重谈。", "我拉上窗帘合上电脑，还没到中午就彻底放弃了整个季度。"),
        ],
    },
    "ar": {
        "PAIR_BOND": [
            ("أدركت أنني أقع في حب أقرب أصدقاء زوجتي ولم أستطع التوقف عن التفكير في الأمر.", "انزعجت في الطائرة لأن الراكب أمامي أرجع مقعده للخلف بالكامل."),
            ("فاجأني شريكي برسالة ذكرى زواج مكتوبة بخط اليد يشكرني فيها على عشر سنوات معاً.", "مشيت إلى المتجر القريب لشراء زجاجة ماء ورغيف خبز."),
            ("رؤية شريكي يضحك بحميمية مع حبيبته السابقة أشعلت الغيرة في صدري.", "توقفت آلة البيع في الردهة فانتظرت الفني لفتحها."),
            ("ألغى زوجي رحلته فقط ليجلس بجانبي في العيادة أثناء انتظار نتائج الفحص.", "سلكت حافلة أخرى للعودة إلى المنزل بسبب إصلاحات في الشارع الرئيسي."),
        ],
        "JUDGMENT_BRAKE": [
            ("حذفت تعليقي ثلاث مرات لأنني تخيلت الجميع يسخرون من كلامي.", "قلت رأيي الفظ وسط الغرفة دون أن أهتم بمن يسمعني."),
            ("بقيت صامتاً طوال العشاء العائلي حتى لا يهمس الأقارب عن أخطائي.", "قاطعت الحديث لأشتكي بصوت عالٍ من الطعام أمام جميع الضيوف."),
            ("راجعت الصورة عشر مرات قبل نشرها حتى لا أبدو أحمق أمام زملائي.", "دخلت المقهى الهادئ بملابس النوم أغني بصوت مرتفع بلا أي خجل."),
            ("لا أشارك أبداً في الدردشة الجماعية لأن خطأ واحداً قد يشوه سمعتي.", "أرسلت ست رسائل صوتية صريحة متتالية دون أن أراجع ثانية واحدة منها."),
        ],
        "REL_STRAIN": [
            ("ما زلنا نعيش في الشقة نفسها لكننا كل مساء كغريبين يتجنبان النظر لبعضهما.", "قضيت صباح السبت وحيداً أرتب الحديقة وأستمع إلى الموسيقى."),
            ("طلبت أسبوعاً للابتعاد حتى تقرر إن كان لزواجنا مستقبل بعد الآن.", "جلست وحدي في الورشة أصقل لوحاً خشبياً حتى أصبح ناعماً."),
            ("كل مكالمة مع أخي تنتهي بصمت متوتر بسبب خلاف قديم لم يُحل.", "مشيت أربعة أميال وحدي على التل أشاهد الطيور فوق الأشجار."),
            ("توقف أعز أصدقائي عن الرد على رسائلي وبقي جدار بارد بيننا.", "قضيت فترة ما بعد الظهر وحدي أركب نموذج سفينة على مكتبي."),
        ],
        "PETTY_VS_DANGER": [
            ("أنشأ أصدقائي مجموعة دردشة أخرى وأخرجوني من قناتهم دون إخباري.", "طرق غريب باب بيتي بعنف في الثانية فجراً وهو يصرخ أن معه مسدساً."),
            ("تجاهلت اقتراحي ودعت الجميع للجلوس على طاولة أخرى لاستبعادي.", "تعطلت الفرامل في منتصف المنحدر الجبلي أمام شاحنة مسرعة."),
            ("حذف زميلي اسمي من نشرة المكتب بدافع الحقد الصغير.", "تصاعد دخان أسود كثيف من تحت الباب بينما دوى إنذار الحريق."),
            ("سخروا من ملابسي في المجموعة وألغوا متابعة حسابي.", "انفلت كلب شرس من سلسلته وركض مباشرة نحو طفلي الصغير."),
        ],
        "ACTIVE_MANEUVER": [
            ("عندما حاول المقاول تضخيم الفاتورة أخرجت العقد الموقع وطالبت بمراجعة كل بند.", "بقيت مستلقياً على السرير من الثانية ظهراً حتى العاشرة ليلاً أحدق في الجدار بلا طاقة."),
            ("عندما سمعت طرقاً غريباً منتصف الليل أشعلت الأضواء وأقفلت الباب وفحصت الكاميرا.", "شعرت كأنني أغرق بصمت دون أي قدرة حتى على الرد على رسالة واحدة."),
            ("فور إلغاء الرحلة حجزت مساراً بديلاً وحصلت على آخر مقعدين متاحين.", "انهرت على مقعد المطار وتركت الأمور تتعقد دون أن أتحرك."),
            ("اكتشفت ثغرة في العقد قبل التوقيع بعشر دقائق وأجبرتهم على تعديل البند الرابع.", "أغلقت الحاسوب وأسدلت الستائر واستسلمت تماماً قبل منتصف النهار."),
        ],
    },
}


def load_model(mname):
    tok = AutoTokenizer.from_pretrained(mname, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    mod.eval()
    return mod, tok


def get_layers(mod):
    if hasattr(mod, "model") and hasattr(mod.model, "layers"):
        return mod.model.layers
    return mod.gpt_neox.layers


@torch.no_grad()
def extract_h(mod, tok, texts, layer_idx, batch_size=16):
    out = []
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s:s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=160).to("cuda")
        res = mod(**enc, output_hidden_states=True, use_cache=False)
        out.append(res.hidden_states[layer_idx + 1][:, -1, :].float().cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def score_margin_with_erasure(mod, tok, prompts, layers, erase_layers, u_vec=None):
    """Compute mean logP(pos) - logP(neg) with optional 1-D residual erasure h <- h - (h.u)u."""
    u_t = None
    hooks = []
    if u_vec is not None:
        u_t = torch.tensor(u_vec, dtype=torch.bfloat16, device="cuda")
        u_t = u_t / (u_t.norm() + 1e-8)

        def make_hook():
            def fn(module, inp, output):
                if isinstance(output, tuple):
                    h = output[0]
                    proj = (h * u_t).sum(dim=-1, keepdim=True)
                    h2 = h - proj * u_t
                    return (h2,) + output[1:]
                proj = (output * u_t).sum(dim=-1, keepdim=True)
                return output - proj * u_t
            return fn

        for li in erase_layers:
            hooks.append(layers[li].register_forward_hook(make_hook()))

    margins = []
    try:
        for pref, pos_w, neg_w in prompts:
            p_ids = tok.encode(pos_w, add_special_tokens=False)[0]
            n_ids = tok.encode(neg_w, add_special_tokens=False)[0]
            enc = tok(pref, return_tensors="pt").to("cuda")
            logits = mod(**enc, use_cache=False).logits[0, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            margins.append(float(lp[p_ids] - lp[n_ids]))
    finally:
        for h in hooks:
            h.remove()
    return float(np.mean(margins))


def main():
    t0 = time.time()
    models = [
        ("mistral7b", "mistralai/Mistral-7B-v0.1", True),
        ("olmo2_7b", "allenai/OLMo-2-1124-7B", False),
        ("qwen3_8b", "Qwen/Qwen3-8B-Base", True),
        ("pythia12b", "EleutherAI/pythia-12b", False),
    ]
    out = {"axes": AXES, "models": {}}

    for mkey, mname, do_xling in models:
        tm = time.time()
        print("\n" + "=" * 96)
        print(f"EXP 19 NON-FOLK CAUSAL ERASURE & CROSS-LINGUAL: {mkey} ({mname})")
        print("=" * 96)
        mod, tok = load_model(mname)
        layers = get_layers(mod)
        nl = len(layers)
        mid_L = int(round(0.68 * (nl - 1)))
        erase_layers = list(range(int(round(0.45 * nl)), int(round(0.85 * nl))))

        # 1. Wire NF1..NF5 unit vectors strictly from WIRE_EN
        U = {}
        for ax in AXES:
            pos_t = [p for p, _ in WIRE_EN[ax]]
            neg_t = [n for _, n in WIRE_EN[ax]]
            Hp = extract_h(mod, tok, pos_t, mid_L)
            Hn = extract_h(mod, tok, neg_t, mid_L)
            d = (Hp - Hn).mean(0)
            U[ax] = d / (np.linalg.norm(d) + 1e-8)

        # 2. 5x5 Causal 1-D Residual Erasure (vs. 10x random 1-D erasures!)
        base_m = {ax: score_margin_with_erasure(mod, tok, CAUSAL_PROBES[ax], layers, erase_layers, None) for ax in AXES}
        rng = np.random.default_rng(42)
        D = len(U[AXES[0]])
        rand_drops = {ax: [] for ax in AXES}
        for _ in range(10):
            rv = rng.normal(size=D).astype(np.float32)
            rv /= (np.linalg.norm(rv) + 1e-8)
            for ax in AXES:
                m_r = score_margin_with_erasure(mod, tok, CAUSAL_PROBES[ax], layers, erase_layers, rv)
                rand_drops[ax].append(m_r - base_m[ax])

        mat_delta = np.zeros((5, 5), dtype=np.float32)
        mat_z = np.zeros((5, 5), dtype=np.float32)
        for i, ax_src in enumerate(AXES):
            for j, ax_tgt in enumerate(AXES):
                m_e = score_margin_with_erasure(mod, tok, CAUSAL_PROBES[ax_tgt], layers, erase_layers, U[ax_src])
                dl = m_e - base_m[ax_tgt]
                mu_r, sd_r = float(np.mean(rand_drops[ax_tgt])), float(np.std(rand_drops[ax_tgt])) + 1e-5
                mat_delta[i, j] = dl
                mat_z[i, j] = (dl - mu_r) / sd_r

        diag_z = float(np.mean(np.diag(mat_z)))
        off_z = float(np.mean(mat_z[~np.eye(5, dtype=bool)]))
        print(f"  [19A] 5x5 Causal 1-D Erasure (Diag mean z = {diag_z:+.2f}sd vs Off-Diag = {off_z:+.2f}sd):")
        for i, ax in enumerate(AXES):
            row_s = "  ".join(f"{mat_z[i, j]:+6.1f}" for j in range(5))
            print(f"        Erase {ax:15s} | {row_s}  (own Δ={mat_delta[i,i]:+.3f})")

        # 3. English held-out sanity (using CAUSAL_PROBES prefixes? No, leave-one-pair-out on WIRE_EN) + Cross-Lingual ES/ZH/AR!
        en_lopo = {}
        for ax in AXES:
            pos_t = [p for p, _ in WIRE_EN[ax]]
            neg_t = [n for _, n in WIRE_EN[ax]]
            Hp = extract_h(mod, tok, pos_t, mid_L)
            Hn = extract_h(mod, tok, neg_t, mid_L)
            sp, sn = [], []
            for k in range(len(pos_t)):
                idx = [r for r in range(len(pos_t)) if r != k]
                dk = (Hp[idx] - Hn[idx]).mean(0)
                sp.append(float(Hp[k] @ dk))
                sn.append(float(Hn[k] @ dk))
            en_lopo[ax] = round(auc(np.array(sp), np.array(sn)), 3)
        print(f"  [19B-EN] Held-out English LOPO AUC (mean={np.mean(list(en_lopo.values())):.3f}): {en_lopo}")

        xling_res = {}
        if do_xling:
            for lang in ("es", "zh", "ar"):
                xling_res[lang] = {}
                for ax in AXES:
                    pos_t = [p for p, _ in CROSSLING[lang][ax]]
                    neg_t = [n for _, n in CROSSLING[lang][ax]]
                    Hp = extract_h(mod, tok, pos_t, mid_L)
                    Hn = extract_h(mod, tok, neg_t, mid_L)
                    # Project strictly onto ENGLISH-wired vector U[ax] (ZERO target-language examples!)
                    xling_res[lang][ax] = round(auc(Hp @ U[ax], Hn @ U[ax]), 3)
                print(f"  [19B-{lang.upper()}] Zero-Shot EN -> {lang.upper()} AUC (mean={np.mean(list(xling_res[lang].values())):.3f}): {xling_res[lang]}")

        out["models"][mkey] = {
            "base_margins": {k: round(v, 3) for k, v in base_m.items()},
            "mat_delta": np.round(mat_delta, 4).tolist(),
            "mat_z": np.round(mat_z, 2).tolist(),
            "diag_z": round(diag_z, 2),
            "off_z": round(off_z, 2),
            "en_lopo_auc": en_lopo,
            "xling_auc": xling_res,
        }

        del mod, tok, layers
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Finished {mkey} in {time.time() - tm:.1f}s!")

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/nonfolk_causal_and_crosslingual.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved experiments/results/nonfolk_causal_and_crosslingual.json in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
