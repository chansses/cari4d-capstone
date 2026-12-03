import re, os, shutil, struct
from xml.sax.saxutils import escape

W = os.path.dirname(os.path.abspath(__file__))
SRC = f"{W}/ref"; DST = f"{W}/out"
SP = "/ceph_data/chanse0727/claude_tmp/claude-20483/-ceph-data-chanse0727/4170f458-f981-4771-b089-1bb0bf22340f/scratchpad"
FIG = f"{SP}/report/figs"
PAPER = f"{SP}/arxiv_src"
REPO = "/ceph_data/chanse0727/repos/CARI4D/experiments"
FORM = "/ceph_data/chanse0727/claude_tmp/claude-20483/-ceph-data-chanse0727/062aaf01-8e9c-443f-96b5-affc09f54917/scratchpad/formulas/out"
if os.path.exists(DST): shutil.rmtree(DST)
shutil.copytree(SRC, DST)

doc = open(f"{SRC}/word/document.xml", encoding="utf8").read()
bstart = doc.index("<w:body>") + len("<w:body>")
body = doc[bstart:]
sect = body[body.rindex("<w:sectPr"):]
cover_end = body.index("<w:tbl>") ; assert cover_end == 0
# cover table = first top-level table
depth, pos = 0, 0
for m in re.finditer(r"<w:tbl>|</w:tbl>", body):
    depth += 1 if m.group(0) == "<w:tbl>" else -1
    if depth == 0: pos = m.end(); break
cover = body[:pos]

FONT = '<w:rFonts w:asciiTheme="minorHAnsi" w:eastAsiaTheme="minorHAnsi" w:hAnsiTheme="minorHAnsi" w:hint="eastAsia"/>'
def run(t, sz=22, b=False, i=False, u=False):
    rpr = FONT + ("<w:b/><w:bCs/>" if b else "") + ("<w:i/><w:iCs/>" if i else "") + ('<w:u w:val="single"/>' if u else "") + f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    return f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(t)}</w:t></w:r>'
def runs(text, sz=22, b=False):
    # **bold**, __underline__
    out = []
    for tok in re.split(r"(\*\*.*?\*\*|__.*?__)", text):
        if not tok: continue
        if tok.startswith("**"): out.append(run(tok[2:-2], sz, True))
        elif tok.startswith("__"): out.append(run(tok[2:-2], sz, b, u=True))
        else: out.append(run(tok, sz, b))
    return "".join(out)

# ---- cover edits ----
def set_para_text(xml, key, new_text, sz=None):
    i = xml.index(key); a = xml.rfind("<w:p ", 0, i); b = xml.index("</w:p>", i) + 6
    p = xml[a:b]
    ppr = re.search(r"<w:pPr>.*?</w:pPr>", p, re.S); ppr = ppr.group(0) if ppr else ""
    r0 = re.search(r"<w:r>(<w:rPr>.*?</w:rPr>)", p, re.S); rpr = r0.group(1) if r0 else ""
    rpr = rpr.replace("<w:lastRenderedPageBreak/>", "")
    newp = f'<w:p>{ppr}<w:r>{rpr}<w:t xml:space="preserve">{escape(new_text)}</w:t></w:r></w:p>'
    return xml[:a] + newp + xml[b:]

TITLE = "CARI4D 기반 단안 영상 사람-물체 상호작용 4D 복원의 재현 및 시간 일관성 개선"
def ptext(p): return "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", p))
def replace_para_by_text(xml, match, new_text):
    out, n = [], 0
    last = 0
    for m in re.finditer(r"<w:p[ >](?:(?!<w:p[ >]).)*?</w:p>", xml, re.S):
        if match in ptext(m.group(0)):
            p = m.group(0)
            ppr = re.search(r"<w:pPr>.*?</w:pPr>", p, re.S); ppr = ppr.group(0) if ppr else ""
            r0 = re.search(r"<w:r>(<w:rPr>.*?</w:rPr>)", p, re.S); rpr = r0.group(1) if r0 else ""
            out.append(xml[last:m.start()]); out.append(f'<w:p>{ppr}<w:r>{rpr}<w:t xml:space="preserve">{escape(new_text)}</w:t></w:r></w:p>')
            last = m.end(); n += 1
    out.append(xml[last:]); return "".join(out), n
cover, n1 = replace_para_by_text(cover, "26-1 프로젝트 최종보고서", "〈 26-2 프로젝트 최종보고서 〉")
cover, n2 = replace_para_by_text(cover, "GaussianAD: Gaussian", TITLE)
assert (n1, n2) == (1, 2), (n1, n2)
gi = cover.index("github.com/chae-lee-bot")
a = cover.rfind("<w:p ", 0, gi); b = cover.index("</w:p>", gi) + 6
GITHUB_URL = os.environ.get("GITHUB_URL", "(GitHub 저장소 주소 기입)")
cover = cover[:a] + '<w:p><w:pPr><w:jc w:val="left"/></w:pPr>' + run(GITHUB_URL, 20) + "</w:p>" + cover[b:]
# 교과목명, 팀원(오찬세 1인), 멘토 없음
cover, n3 = replace_para_by_text(cover, "로봇비전 캡스톤디자인", "캡스톤디자인")
cover, n4 = replace_para_by_text(cover, "팀원: 이채경", "팀원: 오찬세(응용수학과)")
def drop_rows(xml, keys):
    n = 0
    for k in keys:
        for m in list(re.finditer(r"<w:tr[ >](?:(?!<w:tr[ >]).)*?</w:tr>", xml, re.S))[::-1]:
            if k in ptext(m.group(0)):
                xml = xml[:m.start()] + xml[m.end():]; n += 1
    return xml, n
cover, n5 = drop_rows(cover, ["이채경", "김민정", "멘토"])
assert (n3, n4, n5) == (1, 1, 3), (n3, n4, n5)

ABS = [
 "사람이 물체를 들고 옮기거나 밀고 앉는 장면을 영상에서 3차원으로, 그리고 시간에 따라 연속적으로 복원하는 기술은 AR/VR 콘텐츠 제작, 로봇의 모방 학습, 동작 분석 등 여러 분야의 기반이 된다. 하지만 단안 RGB 영상에는 깊이 정보가 없고 사람의 몸과 손이 물체를 자주 가리며, 처음 보는 물체는 형상조차 알 수 없다. 최근 제안된 CARI4D는 깊이 추정, 사람 자세 추정, 3D 물체 생성, 6D 물체 자세 추정 기반 모델을 결합하고 학습된 보정 네트워크 CoCoNet과 접촉 기반 최적화를 더해 이 문제를 카테고리에 상관없이 풀었다.",
 "본 연구에서는 마스크와 메시가 미리 준비된 공개 데모에 의존하지 않고, BEHAVE 원본 데이터에서 CARI4D의 추론과 학습 과정을 처음부터 재현하였다. 공개되지 않은 학습 데이터 생성 절차를 직접 구성하여 56개 학습 시퀀스로 CoCoNet을 다시 학습했고, 재현 과정에서 프레임 인덱스 오류, 물체 템플릿 원점 불일치, 저장 장치 병목 등 여러 문제를 찾아 해결하였다. 이어서 가림 구간에서 물체 자세가 흔들리고 뒤집히는 문제를 줄이기 위해 학습 입력 자세를 정제하는 방법과, 물체의 회전·이동 속도 및 손-물체 상대 위치를 맞추는 시간·접촉 손실항을 추가하는 방법을 각각 실험하였다.",
 "BEHAVE 테스트 영상 61개에서 재현 파이프라인은 CD-c 9.24cm, 직접 학습한 모델은 9.28cm를 기록하여 논문 결과(9.23cm)와 같은 수준을 확인하였다. 대칭을 고려해 설계한 손실항을 추가한 모델은 정확도를 거의 유지하면서 물체 이동의 가속도 오차를 9.2%, 떨림을 10.0%, 회전 떨림을 5.1% 줄였다. 반면 입력 자세 정제는 개선 폭이 작았으며, 학습 손실 분석을 통해 정제 과정의 스플라인 외삽 오류를 발견하였다."]
for key, new in zip(["산업 현장에서 제품의 품질", "특히 3D Gaussian Splatting은 장면을", "실험 결과 MAD-Sim, MulSen-AD"], ABS):
    cover = set_para_text(cover, key, new)
assert "Gaussian" not in re.sub(r"<[^>]+>", "", cover), "leftover"

# ---- body helpers ----
SP_AUTO = '<w:spacing w:before="100" w:beforeAutospacing="1" w:after="100" w:afterAutospacing="1"/>'
def P(t): return f'<w:p><w:pPr>{SP_AUTO}<w:jc w:val="both"/></w:pPr>{runs(t)}</w:p>'
def PL(lines):  # several lines in one paragraph (첫째/둘째 style)
    inner = "<w:r><w:br/></w:r>".join(runs(l) for l in lines)
    return f'<w:p><w:pPr>{SP_AUTO}<w:jc w:val="both"/></w:pPr>{inner}</w:p>'
def H(t, sz):
    return (f'<w:p><w:pPr><w:keepNext/><w:snapToGrid w:val="0"/><w:spacing w:before="360" w:after="120" w:line="276" w:lineRule="auto"/></w:pPr>'
            f'{run(t, sz, True)}</w:p>')
def H1(t): return H(t, 30)
def H2(t): return H(t, 26)
def H3(t): return H(t, 23)
def BUL(t): return f'<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="2"/></w:numPr><w:spacing w:before="40" w:after="40"/></w:pPr>{runs(t)}</w:p>'
def NUM(t, nid=3): return f'<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="{nid}"/></w:numPr><w:spacing w:before="40" w:after="40"/></w:pPr>{runs(t)}</w:p>'
def CAP(label, title, desc=""):
    return (f'<w:p><w:pPr><w:spacing w:before="60" w:after="240"/><w:jc w:val="center"/></w:pPr>'
            f'{run(label + " ", 20, True)}{run(title, 20, True)}{runs(" " + desc, 20) if desc else ""}</w:p>')
def BLANK(): return f'<w:p><w:pPr>{SP_AUTO}</w:pPr></w:p>'

media, rels, pid = [], [], [5000]
def IMG(path, width_in, label=None, title="", desc=""):
    pid[0] += 1; n = pid[0]; name = f"img_{n}.png"; media.append((path, name))
    rid = f"rIdN{n}"; rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/>')
    w, h = struct.unpack(">II", open(path, "rb").read(24)[16:24]); cx = int(width_in * 914400); cy = int(cx * h / w)
    d = (f'<w:r><w:rPr><w:noProof/></w:rPr><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{n}" name="그림 {n}"/>'
         f'<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
         f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
         f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="{n}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
         f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
         f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')
    s = f'<w:p><w:pPr>{"<w:keepNext/>" if label else ""}<w:spacing w:before="200" w:after="0"/><w:jc w:val="center"/></w:pPr>{d}</w:p>'
    return s + (CAP(label, title, desc) if label else "")

def TABLE(rows, widths, label, title, desc="", head_rows=1, mid_after=(), left_cols=(0,), vline_after=0):
    """booktabs style: thick top/bottom rule, thin rule under header (and after rows in mid_after), vertical line after column vline_after."""
    total = sum(widths); nr = len(rows)
    def bd(top=None, bottom=None, right=None):
        x = ""
        for side, v in (("top", top), ("left", None), ("bottom", bottom), ("right", right)):
            x += f'<w:{side} w:val="single" w:sz="{v}" w:space="0" w:color="000000"/>' if v else f'<w:{side} w:val="nil"/>'
        return f"<w:tcBorders>{x}</w:tcBorders>"
    xml = (f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
           '<w:tblBorders><w:top w:val="nil"/><w:left w:val="nil"/><w:bottom w:val="nil"/><w:right w:val="nil"/><w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>'
           '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="30" w:type="dxa"/><w:left w:w="80" w:type="dxa"/><w:bottom w:w="30" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'
           '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr><w:tblGrid>'
           + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>")
    for ri, row in enumerate(rows):
        head = ri < head_rows
        top = 12 if ri == 0 else (4 if (ri - 1) in mid_after else None)
        bottom = 12 if ri == nr - 1 else (6 if ri == head_rows - 1 else None)
        xml += "<w:tr>" + ('<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>' if head else '<w:trPr><w:cantSplit/></w:trPr>')
        for ci, (c, w) in enumerate(zip(row, widths)):
            right = 4 if (vline_after is not None and ci == vline_after) else None
            jc = "left" if ci in left_cols else "center"
            xml += (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{bd(top, bottom, right)}<w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr><w:spacing w:before="0" w:after="0"/><w:jc w:val="{jc}"/></w:pPr>{runs(c, 18, b=head)}</w:p></w:tc>')
        xml += "</w:tr>"
    xml += "</w:tbl>"
    return xml + CAP(label, title, desc)

def EQ(png, w, tag):
    return IMG(png, w).replace('<w:jc w:val="center"/></w:pPr>', '<w:jc w:val="center"/></w:pPr>', 1) + \
        f'<w:p><w:pPr><w:spacing w:before="0" w:after="120"/><w:jc w:val="right"/></w:pPr>{run(tag, 20)}</w:p>'

B = []; add = B.append

# ================= 1. 서론 =================
add(H1("1. 서론"))
add(H2("1.1. 연구배경"))
add(P("사람은 일상에서 끊임없이 물체와 상호작용한다. 의자를 들어 옮기고, 상자를 밀고, 가방을 메고, 테이블에 기대어 선다. 이러한 사람-물체 상호작용(Human-Object Interaction, HOI)을 영상으로부터 3차원으로, 그리고 시간 축을 따라 연속적으로 복원하는 기술을 4D 상호작용 복원이라 한다. 복원 결과는 AR/VR 콘텐츠와 애니메이션 제작, 사람의 시연 영상을 보고 동작을 배우는 로봇 모방 학습, 스포츠와 재활 분야의 동작 분석 등에 바로 활용될 수 있다."))
add(P("이 문제는 여러 대의 카메라나 깊이 센서가 있으면 비교적 쉽게 풀 수 있지만, 실제로 가장 흔한 입력은 휴대폰이나 인터넷 영상과 같은 단안 RGB 영상이다. 단안 영상에는 깊이 정보가 없어 크기와 거리를 구분하기 어렵고, 사람의 몸과 손이 물체를 자주 가린다. 또한 실제 환경에서 마주치는 물체는 대부분 처음 보는 것이므로 미리 준비된 3D 템플릿을 기대하기 어렵다."))
add(P("최근에는 단일 영상으로부터 깊이, 사람 자세, 물체 형상, 물체 자세를 추정하는 대규모 기반 모델(foundation model)이 빠르게 발전하였다. CARI4D[1]는 이러한 기반 모델들의 예측을 하나의 미터 단위 공간으로 정렬해 초기값을 만들고, 학습된 보정 네트워크 CoCoNet과 접촉 기반 최적화로 사람과 물체를 함께 다듬는 방식으로, 물체의 종류에 상관없이 단안 영상에서 4D 상호작용을 복원한 첫 연구이다."))
add(H2("1.2. 연구 필요성"))
add(P("CARI4D는 코드와 학습된 가중치를 공개했지만, 공개 데모는 마스크와 물체 메시가 이미 만들어진 압축 파일을 사용하여 파이프라인의 앞 단계 대부분을 건너뛴다. 또한 CoCoNet 학습 데이터를 만드는 과정은 공개되어 있지 않다. 따라서 실제 원본 데이터에서 파이프라인이 논문만큼 동작하는지, 그리고 모델을 수정하고 다시 학습할 수 있는지는 직접 재현해 보지 않으면 알 수 없다."))
add(PL(["재현 과정에서 결과 영상을 직접 살펴본 결과, 다음 두 가지 문제가 눈에 띄었다.",
        "첫째, 물체 자세의 초기값을 제공하는 FoundationPose[6]는 사람이 물체를 가리는 구간에서 자세가 크게 흔들리고, 상자나 쓰레기통처럼 대칭인 물체에서는 180° 뒤집힌 해를 자주 고른다.",
        "둘째, CoCoNet의 학습 손실은 모든 항이 프레임별로 독립이며 사람과 물체를 따로 다룬다. 따라서 프레임 사이의 회전 변화나, 손에 들린 물체는 손과 함께 움직여야 한다는 관계를 직접 학습하지 못한다.",
        "따라서 추론 파이프라인은 그대로 두고, 학습 단계에서 시간 일관성과 손-물체 관계를 보강하는 방법이 필요하다."]))
add(H2("1.3. 연구 목표"))
add(PL(["본 연구의 목표는 다음과 같다.",
        "첫째, BEHAVE[2] 테스트 영상에서 CARI4D의 추론 파이프라인 전체를 원본 데이터부터 실행하여 논문의 정확도를 재현한다.",
        "둘째, 공개되지 않은 학습 데이터 생성 절차를 구성하고 CoCoNet을 직접 학습하여, 공개 가중치와 같은 수준의 모델과 이후 수정·재학습이 가능한 학습 환경을 확보한다.",
        "셋째, 물체 자세의 떨림과 뒤집힘을 줄이기 위해 학습 입력 자세를 정제하는 방법과 시간·접촉 손실항을 추가하는 방법을 같은 조건에서 학습하고 비교한다."]))

# ================= 2. 관련연구 =================
add(H1("2. 관련연구"))
add(H2("2.1. 단안 영상 기반 사람-물체 상호작용 복원"))
add(P("초기의 사람-물체 상호작용 복원 연구는 여러 대의 RGB-D 카메라를 사용하거나, 물체의 3D 템플릿이 주어진다고 가정하고 사람과 물체의 자세를 추적하는 데 집중하였다. VisTracker[7]는 단안 RGB 영상에서 물체가 가려지는 구간을 움직임 보간으로 채우며 사람과 물체를 추적했지만 물체 템플릿을 알아야 한다. InterTrack[8]은 형상 복원 모델을 이용해 템플릿 없이 사람과 물체를 점군 형태로 복원하지만, 학습한 물체 카테고리 안에서만 동작하고 프레임마다 크기가 정규화되어 전역 위치가 일관되지 않는다. 즉 기존 방법들은 처음 보는 종류의 물체로 일반화하기 어렵다는 공통된 한계를 가진다."))
add(H2("2.2. 3D 추론을 위한 기반 모델"))
add(P("CARI4D가 사용하는 기반 모델은 다음과 같다."))
add(BUL("UniDepth[3]: 단일 영상에서 카메라 내부 파라미터와 미터 단위 깊이를 함께 추정한다."))
add(BUL("NLF[4]: 사람의 3D 표면 점을 추정한 뒤 SMPL-H[9] 사람 모델 파라미터로 맞춘다."))
add(BUL("Hunyuan3D-2[5]: 물체가 보이는 한 장의 영상에서 텍스처가 있는 3D 메시를 생성한다."))
add(BUL("FoundationPose[6]: 처음 보는 물체의 메시와 RGB-D 입력으로 물체의 6D 자세(회전과 이동)를 추정한다."))
add(P("각 모델은 단독으로는 강력하지만 서로 다른 좌표계와 크기 기준을 가지므로, 예측을 그대로 합치면 사람과 물체가 떨어져 있거나 서로 파고드는 결과가 나온다."))
add(H2("2.3. CARI4D"))
add(IMG(f"{PAPER}/pipeline.png", 6.2, "그림 1.", "CARI4D 방법 개요 [1].", "물체 메시와 미터 스케일 추정(§3.1), 사람·물체 초기화(§3.2), CoCoNet 보정과 접촉 추론(§3.3), 접촉 기반 최적화(§3.4)로 구성된다."))
add(P("CARI4D의 전체 구조는 그림 1과 같이 네 단계로 구성된다. 첫 번째 단계에서는 첫 프레임에서 Hunyuan3D로 물체 메시를 만들고, 여러 후보 크기에 대해 FoundationPose를 실행하여 관측된 물체 점군과 가장 잘 맞는 크기를 고른다. 두 번째 단계에서는 UniDepth 깊이를 기준으로 NLF 사람 자세를 정렬하고, FoundationPose가 내놓는 여러 자세 후보 중 마스크 IoU와 이전 프레임과의 회전 차이를 기준으로 자세를 골라 물체의 초기 궤적을 만든다."))
add(P("세 번째 단계의 CoCoNet은 초기 자세로 사람과 물체를 렌더링한 영상과 실제 관측 영상을 함께 입력받는 render-and-compare 구조의 네트워크이다(그림 2). RGB 영상과 xyz 좌표 지도, 마스크를 각각 DINO 인코더로 특징화한 뒤 96프레임 창 단위의 시공간 어텐션으로 처리하고, 각 프레임의 사람·물체 자세 보정량과 양손의 접촉 여부를 출력한다. 마지막 단계에서는 예측된 접촉을 이용해 손과 물체 사이 거리, 2D 관절 투영, 물체 마스크, 관통, 가속도 항으로 구성된 목적 함수를 최적화한다."))
add(IMG(f"{PAPER}/x/figures/supp-fig1_network.png", 6.2, "그림 2.", "CoCoNet 네트워크 구조 [1].", "a는 관측 영상, b는 렌더링 영상을 의미한다."))
add(P("CoCoNet의 학습 손실은 물체의 상대 회전과 이동에 대한 L1 손실, 절대 회전 손실, 사람의 회전·이동 보정량과 관절 위치, 체형에 대한 손실, 손 접촉에 대한 이진 교차 엔트로피로 구성된다. 물체 자세 손실에는 물체의 대칭 변환을 고려하여 GT의 대칭 해 중 가장 가까운 것과 비교하는 대칭 손실[10]이 적용된다. 공개 설정에서 속도 손실은 0으로 꺼져 있다."))
add(H2("2.4. 기존 연구의 한계"))
add(PL(["CARI4D 논문과 재현 결과를 종합하면 다음과 같은 한계를 확인할 수 있다.",
        "첫째, 학습 데이터 생성 절차가 공개되지 않아 CoCoNet을 수정하거나 다른 데이터로 다시 학습하기 어렵다.",
        "둘째, CoCoNet의 입력이 되는 FoundationPose 물체 자세는 가림과 대칭에 취약하며, 이 오차가 최종 결과의 떨림으로 남는다.",
        "셋째, CoCoNet의 손실은 프레임별·대상별로 독립이어서 시간 일관성과 손-물체 관계를 직접 학습하지 않는다.",
        "본 연구는 첫 번째 한계를 재현을 통해 해결하고, 두 번째와 세 번째 한계를 각각 학습 데이터 정제와 손실항 추가로 보완하고자 하였다."]))

# ================= 3. 데이터셋 구축 =================
add(H1("3. 재현 환경 및 학습 데이터 구축"))
add(H2("3.1. 데이터셋 개요"))
add(P("BEHAVE[2]는 4대의 Kinect 카메라로 8명의 참여자가 20종의 물체와 상호작용하는 장면을 촬영한 데이터셋이다. 물체에는 의자, 상자, 가방, 요가매트, 쓰레기통, 모니터, 테이블, 여행가방 등이 포함되며, 모든 프레임에 사람의 SMPL-H 파라미터와 물체의 GT 자세, 접촉 정보가 제공된다. 공식 분할은 Date03 촬영분을 테스트에, 나머지를 학습에 사용한다."))
add(P("평가는 논문과 같이 첫 프레임에서 물체가 잘 보이는 카메라 시점을 고른 Date03 영상을 사용하였다. 논문은 62개 영상을 사용했으나 그중 1개는 원본 데이터가 손상되어 있어 61개로 평가하였다. 학습에는 공식 학습 분할에서 20종의 물체가 고르게 포함되도록 고른 56개 시퀀스를 사용했으며, 각 시퀀스의 4개 카메라를 모두 사용하여 총 54,740개의 학습 클립을 만들었다. 논문은 BEHAVE와 HODome을 함께 학습했지만 HODome 데이터는 확보하지 못하여 BEHAVE만 사용하였다."))
add(H2("3.2. 학습 데이터 생성 과정"))
add(P("CoCoNet은 사람과 물체를 초기 자세로 렌더링한 영상과 관측 영상을 입력으로 받으므로, 학습 시퀀스마다 추론 파이프라인의 앞 단계를 똑같이 실행해야 한다. 논문의 설명에 따라 다음 과정을 구성하였다."))
for t in ["원본 영상과 마스크 추출 및 패킹",
          "UniDepth 깊이 추정 후 GT 깊이에 맞춘 스케일·이동 정렬",
          "NLF 사람 자세 추정 및 정렬된 깊이에 맞춘 위치 보정",
          "FoundationPose 물체 자세 추정 (카메라 4대 각각, 정방향·역방향)",
          "사람-물체 거리 계산 및 렌더링 입력(render h5) 생성",
          "GT 대비 자세 품질 검사와 학습 로더를 이용한 읽기 검사"]:
    add(NUM(t))
add(P("논문에서 밝힌 대로 학습 데이터에서는 추정 깊이를 GT 깊이에 맞춰 정렬한 뒤 사람과 물체를 초기화한다. 이렇게 하면 깊이 추정기의 절대 오차가 제거되어 네트워크가 사람과 물체의 상대적 관계 보정에 집중할 수 있다. 전 과정은 단계별 작업을 클러스터에 제출하고 끝나면 다음 단계를 넣는 자동 실행 스크립트로 처리했으며, 56개 시퀀스를 약 1주일에 걸쳐 3개 흐름으로 병렬 처리하였다. 생성된 학습 입력은 시퀀스당 약 16GB, 중간 결과를 포함하면 약 1.5TB이다."))
add(P("전처리가 올바른지는 저자가 예제로 공개한 것과 같은 물체(chairblack)로 확인하였다. 우리가 만든 FoundationPose 결과의 회전 오차 중앙값은 2.4~4.8°로 저자 예제의 2.1~3.6°와 같은 수준이었다. 반면 대칭이 있거나 많이 가려지는 물체는 결과가 크게 나빴는데, 예를 들어 가방은 회전 오차 중앙값이 14~21°였고 90° 이상 틀린 프레임이 21~33%에 달했다. 이 결과가 4장에서 입력 자세의 품질을 다루게 된 직접적인 계기가 되었다."))
add(H2("3.3. 재현 과정에서 발견한 문제"))
add(P("원본 데이터에서 파이프라인을 실행하면서 논문이나 공개 코드에서는 드러나지 않았던 문제들을 발견하였다. 저장소의 원본 코드는 가능한 한 수정하지 않고, 별도의 래퍼 스크립트와 경로 연결로 해결하여 원래 구현과의 차이를 최소화하였다. 주요 문제와 대응은 표 1과 같다."))
add(TABLE([["문제", "영향", "대응"],
           ["영상 프레임 인덱스가 1장씩 밀림", "모든 프레임의 입력이 어긋남", "영상 읽기 코드 수정"],
           ["텍스처 없는 물체 메시 생성", "이후 렌더링 단계 실패", "기본 텍스처 추가 도구 작성"],
           ["공개 물체 템플릿의 원점 불일치", "20개 중 14개가 0.9~1.4m 어긋남", "중심을 맞춘 템플릿 생성"],
           ["사람 체형 파라미터 개수 불일치", "학습 로더와 형식이 맞지 않음", "10개 기준으로 정렬 재실행"],
           ["마스크·GT가 영상보다 먼저 끝남", "물체 자세 추정 중단", "추정 구간을 GT 구간으로 제한"],
           ["학습 입력 파일의 분산 저장", "학습 속도 26초/step", "클립 단위 재배치(59초에서 10.6초)"],
           ["체크포인트 재개 시 메모리 부족", "학습 작업 반복 종료", "CPU 변환 후 재개, 메모리 조정"]],
          [3000, 2900, 3100], "표 1.", "재현 과정에서 발견한 주요 문제와 대응.", vline_after=0))
add(H2("3.4. 학습 환경 구성"))
add(P("논문은 A100 8장으로 약 38시간 학습했지만, 본 연구에서는 RTX 3090 4장을 사용하였다. 유효 배치 크기 16을 맞추기 위해 GPU당 배치 2, GPU 4장, 기울기 누적 2를 사용했고, 메모리를 줄이기 위해 gradient checkpointing을 적용하였다. 학습 라이브러리가 GPU 수만큼 학습률 스케줄러를 진행시킨다는 점을 확인하여, 공개 가중치와 같은 31.25k step 동안 학습하도록 설정하였다."))
add(P("첫 학습은 예상보다 3배 이상 느렸는데, 원인은 네트워크 저장 장치에 흩어져 저장된 학습 입력 파일의 무작위 읽기였다. 하나의 96프레임 클립이 약 1.1GB 범위에 흩어져 있어, 56개 파일을 클립 단위로 다시 배치하고 해시로 내용이 같은지 검증하였다. 그 결과 첫 읽기 시간이 59초에서 10.6초로 줄었고, 학습 속도는 약 19초/step으로 안정되었다."))

# ================= 4. 제안 방법 =================
add(H1("4. 제안 방법"))
add(H2("4.1. 전체 실험 구성"))
add(IMG(f"{FIG}/fig_pipeline.png", 6.2, "그림 3.", "본 연구의 실험 구성.", "같은 56개 시퀀스와 학습 설정에서 학습 입력 자세(실험 1) 또는 손실 함수(실험 2)만 바꾸어 기준선과 비교한다."))
add(P("본 연구는 그림 3과 같이 같은 학습 데이터와 설정으로 세 모델을 학습하였다. 기준선은 논문 설정 그대로 학습한 모델이고, 실험 1은 학습 입력의 물체 자세만 정제한 모델, 실험 2는 원본 입력에 손실항만 추가한 모델이다. 한 번에 한 가지 요인만 바꾸어 개선의 원인을 분명히 하고자 하였다. 또한 두 실험 모두 테스트에서는 정제하지 않은 원본 FoundationPose 자세를 입력으로 사용하였다. 추론 파이프라인을 바꾸지 않고 학습만으로 결과가 좋아지는지를 확인하기 위해서이다."))
add(H2("4.2. 학습 입력 자세 정제 (실험 1)"))
add(P("첫 번째 방법은 CoCoNet이 학습하는 입력 자체를 더 깨끗하게 만드는 것이다. FoundationPose가 함께 출력하는 가시성(visibility) 값을 기준으로 각 프레임을 물체가 잘 보이는 구간과 가려진 구간으로 나누고, 두 구간을 서로 다르게 처리하였다."))
add(H3("4.2.1. Track1: 가시 구간 평활화"))
add(P("가시성이 0.5 이상인 구간에서는 작은 떨림을 Savitzky-Golay 필터[11](창 길이 7, 2차 다항식)로 평활화하였다. 이동은 좌표에 바로 필터를 적용하고, 회전은 절대 회전 대신 연속한 두 프레임 사이의 상대 회전을 회전 벡터로 바꾸어 필터를 적용한 뒤 다시 누적하였다. 또한 한 프레임에 20° 이상 회전이 바뀌는 지점은 뒤집힘으로 보고 그 지점을 경계로 구간을 나누어, 뒤집힌 자세가 주변 프레임의 평활화에 섞이지 않도록 하였다. 그림 4는 의자를 들어 올리는 장면의 예시이다. 원본 자세는 프레임마다 회전이 10° 이상 튀지만, Track1을 적용한 자세는 GT와 비슷한 매끄러운 궤적을 따른다."))
add(IMG(f"{REPO}/track1_track2_reproduction/track1_filmstrip/Date03_Sub03_chairblack_lift_f1113_n8_s1.png", 6.0, "그림 4.", "Track1 적용 예시.", "위에서부터 원본 FoundationPose, Track1, GT, 윤곽선 비교이며, 아래 그래프는 프레임 간 회전·이동 변화량이다."))
add(H3("4.2.2. Track2: 가림 구간 손 부착"))
add(P("가시성이 0.5보다 낮은 구간에서는 물체가 손에 단단히 붙어 함께 움직인다고 가정하였다. 구간 바로 앞 6개 프레임에서 손목과 물체 사이의 상대 변환을 평균하여 고정하고, 평활화한 손목 궤적을 따라 물체를 옮겼다. 구간의 시작과 끝에서는 실제 추적 자세와 짧게 섞어 경계가 끊기지 않게 하였다. 손이 물체에서 15cm 이상 떨어져 있어 부착 조건이 맞지 않으면, 구간 양쪽의 신뢰할 수 있는 프레임을 앵커로 3차 스플라인 보간을 사용하였다."))
add(P("56개 시퀀스의 카메라 224개 전체에 적용한 결과는 표 2와 같다. 가시 구간의 정확도와 전체 부드러움은 좋아졌지만, 가려진 구간의 정확도는 오히려 나빠졌다. 학습 데이터는 테스트 영상보다 가림 비율이 훨씬 높고(가방은 59~72%), 그 구간의 원본 자세가 생각보다 정확했기 때문이다. 그럼에도 학습 데이터 전체에 함께 적용해야 효과를 판단할 수 있다고 보고, 두 트랙을 모두 적용한 데이터로 학습 입력을 다시 만들어 처음부터 재학습하였다."))
add(TABLE([["지표", "원본 FP", "Track1+2"],
           ["회전 가속도 오차 (°) ↓", "35", "**18**"],
           ["회전 떨림 오차 (°) ↓", "61", "**30**"],
           ["가시 구간 이동 오차 (cm) ↓", "6.6", "**6.2**"],
           ["가림 구간 회전 오차, 대칭 고려 (°) ↓", "**19**", "41"],
           ["가림 구간 이동 오차 (cm) ↓", "**12**", "17"]],
          [4400, 1800, 1800], "표 2.", "학습 데이터의 물체 자세 품질 변화.", "BEHAVE 학습 56개 시퀀스, 카메라 224개의 중앙값 기준.", vline_after=0))
add(H2("4.3. 시간·접촉 일관성 손실 (실험 2)"))
add(P("두 번째 방법은 같은 목표를 데이터가 아니라 학습 목적 함수에 직접 넣는 것이다. 기존 CARI4D 손실에 물체의 회전·이동 속도와 손-물체 상대 위치·속도를 GT와 맞추는 4개의 항을 더하였다. 전체 손실은 식 (1)과 같으며, 가중치는 λ1 = 1, λ2 = 1, λ3 = 0.2, λ4 = 0.3으로 두었다. 모든 항은 추론 시와 같은 방식으로 계산한 물체의 절대 자세(R̂, t̂)에 적용되며, B는 배치 크기, T는 96프레임 창 길이이다. 구현은 기존 학습 코드를 상속한 별도 파일로 작성하여 저장소의 원본 코드를 수정하지 않았다."))
add(EQ(f"{FORM}/total.png", 4.6, "(1)"))
add(H3("4.3.1. 물체 회전 속도 항"))
add(P("식 (2)는 예측한 한 프레임 동안의 회전 변화를 GT 회전 변화와 비교한다. mₜ는 연속한 두 프레임이 모두 유효할 때만 1이 되는 마스크이다. Sₖ는 물체의 대칭 회전으로, 가장 잘 맞는 대칭을 골라 비교하기 때문에 서로 구분되지 않는 대칭 해끼리 바뀌는 것에는 벌점을 주지 않는다. 절대 회전의 정확도는 기존 손실이 맡고, 이 항은 프레임 사이의 떨림과 갑작스러운 뒤집힘을 줄이는 역할을 한다."))
add(EQ(f"{FORM}/rvelo.png", 4.4, "(2)"))
add(H3("4.3.2. 물체 이동 속도 항"))
add(P("식 (3)은 물체 중심의 프레임 간 이동량을 GT 이동량과 맞춘다. 정지한 물체가 제자리에서 떨리는 현상을 직접 억제한다. 기존 코드에도 속도 손실이 있었으나 꺼져 있었고 유효 프레임 마스크가 없어, 마스크를 포함해 새로 구현하였다."))
add(EQ(f"{FORM}/tvelo.png", 4.1, "(3)"))
add(H3("4.3.3. 손-물체 상대 위치 항"))
add(P("식 (4)의 dₜ,ⱼ는 손목 관절 j에서 물체 중심까지의 벡터이며, cₜ,ⱼ는 GT에서 해당 손이 물체에 닿아 있는 프레임에서만 1이다. 가중치 wₜ는 물체의 가시성 vₜ가 낮을수록 커져서 가려진 구간에 최대 2배의 비중을 준다. Track2의 '가려지면 손을 따라간다'는 아이디어를 데이터가 아닌 손실로 옮긴 것이다. 식 (5)는 이를 이용한 손실이다."))
add(EQ(f"{FORM}/hoi_def.png", 5.0, "(4)"))
add(EQ(f"{FORM}/hoi.png", 2.9, "(5)"))
add(H3("4.3.4. 손-물체 상대 속도 항"))
add(P("식 (6)은 두 프레임 연속으로 접촉이 유지될 때 상대 위치의 변화량을 GT와 맞춘다. 식 (5)가 위치 자체를 맞춘다면, 이 항은 위치가 조금 틀리더라도 손과 물체가 함께 움직이도록 만든다."))
add(EQ(f"{FORM}/hoiv.png", 5.4, "(6)"))
add(H2("4.4. 대칭 물체에 대한 고려"))
add(P("처음에는 식 (2)에서 대칭 회전 Sₖ 없이 회전 변화를 비교하도록 설계하였다. 그러나 본 학습 전에 기준선 모델의 출력을 분석한 결과, 이 방식에 문제가 있음을 확인하였다. 기준선 모델은 대칭을 고려한 프레임별 회전 오차의 중앙값이 0.6°로 매우 작았지만, 프레임 사이 회전 변화의 오차는 평균 15.2°로 컸다(표 3). 대칭을 고려하여 다시 계산하면 이 값이 3.8°로 떨어지므로, 모델이 프레임마다 서로 다른 대칭 해를 고르고 있었던 것이다. 이러한 전환은 대칭 물체에서 눈으로는 구분되지 않으므로 오류가 아니다. 대칭을 고려하지 않은 손실은 이것에 벌점을 주어 학습을 방해하게 되므로, 물체마다 주석된 대칭 회전(평균 70개) 중 최솟값을 취하도록 수정하였다."))
add(TABLE([["데이터", "평균, 대칭 무시 (°)", "30° 초과, 대칭 무시", "평균, 대칭 고려 (°)", "30° 초과, 대칭 고려"],
           ["학습", "15.2", "10.1%", "3.8", "1.8%"],
           ["검증 (boxlong)", "52.3", "33.6%", "2.1", "0.0%"]],
          [2200, 1700, 1700, 1700, 1700], "표 3.", "기준선 모델의 프레임 간 회전 변화 오차.", "같은 예측이라도 대칭을 고려하면 오차 대부분이 사라진다.", vline_after=0))
add(P("수정한 손실로 2시간 시험 학습을 진행하여 수치 발산이나 메모리 문제가 없음을 확인했고, 추가한 각 항의 기울기 크기가 기존 손실 대비 0.2~2.4배로 학습을 지배하지 않는 수준임을 확인한 뒤 본 학습을 진행하였다."))

# ================= 5. 실험 환경 =================
add(H1("5. 실험 환경"))
add(H2("5.1. 평가 데이터 및 절차"))
add(P("모든 모델은 BEHAVE Date03의 61개 영상에서 평가하였다. 각 영상에 대해 원본 FoundationPose 자세를 입력으로 CoCoNet 보정과 접촉 기반 최적화를 모두 실행하고, 최종 결과를 공식 평가 스크립트로 GT와 비교하였다. 논문과 같이 첫 프레임의 사람 메시를 GT에 정렬한 변환을 전체 영상에 그대로 적용하므로, 시간에 따른 위치 드리프트도 오차에 반영된다."))
add(H2("5.2. 평가 지표"))
add(P("정확도는 사람(CD-h), 물체(CD-o), 결합 메시(CD-c)의 Chamfer 거리로 측정하며 단위는 cm이다. 추가로 물체의 회전 오차와 이동 오차, 사람 정점 오차(v2v), 손 접촉 예측 정확도를 함께 보고하였다. 움직임의 부드러움은 논문과 같이 사람 관절의 가속도 오차(Acc-h)와 물체 이동의 가속도 오차(Acc-o)로 측정하고, 여기에 저크(jitter) 오차를 더하였다. 또한 본 연구의 관심 대상인 물체 회전의 부드러움을 보기 위해 회전에 대한 가속도·저크 오차(Acc-r, Jit-r)를 같은 방식으로 계산하였다. 접촉 정확도를 제외한 모든 지표는 낮을수록 좋다."))
add(H2("5.3. 실험 설정"))
add(P("세 모델은 다음과 같은 같은 설정으로 학습하였다."))
for t in ["학습 데이터: BEHAVE 56개 시퀀스, 54,740개 클립",
          "Optimizer: AdamW[12], learning rate 1e-4",
          "Temporal window: 96 frames",
          "Effective batch size: 16 (GPU당 2 × 4 GPU × 기울기 누적 2)",
          "Training steps: 31.25k",
          "GPU: NVIDIA RTX 3090 × 4",
          "추가 손실 가중치(실험 2): λ1 = 1, λ2 = 1, λ3 = 0.2, λ4 = 0.3, α = 1"]:
    add(BUL(t))
add(P("체크포인트는 200 step마다 저장하였으며, 평가에는 세 모델 모두 마지막 체크포인트를 사용하였다."))

# ================= 6. 결과 =================
add(H1("6. 실험 결과 및 분석"))
add(H2("6.1. 재현 결과"))
add(P("표 4는 BEHAVE 테스트 세트에서의 결과를 논문 Table 1과 같은 형식으로 정리한 것이다. 위쪽 세 줄은 논문에 보고된 값이고, 아래 두 줄이 본 연구의 결과이다. 공개 가중치로 우리 파이프라인을 실행한 결과와 우리가 직접 학습한 모델 모두 Chamfer 거리에서 논문과 0.2cm 이내로 일치하였다. 학습 데이터가 논문보다 적은 BEHAVE 56개 시퀀스뿐이었음에도 같은 수준을 얻었으므로, 전처리부터 학습까지의 재현이 성공적으로 이루어졌다고 판단하였다."))
add(TABLE([["Method", "CD-h ↓", "CD-o ↓", "CD-c ↓", "Acc-h ↓", "Acc-o ↓"],
           ["InterTrack [8]*", "25.71", "47.66", "30.20", "5.23", "5.64"],
           ["VisTracker [7]*", "13.52", "18.29", "14.22", "**0.54**", "0.77"],
           ["CARI4D [1]*", "7.74", "**12.05**", "**9.23**", "1.14", "**0.75**"],
           ["CARI4D, 공개 가중치 (재현)", "**7.68**", "12.21", "9.24", "1.19", "1.07"],
           ["CARI4D, 직접 학습 (Ours)", "7.76", "12.23", "9.28", "1.23", "1.07"]],
          [3300, 1150, 1150, 1150, 1150, 1150], "표 4.", "BEHAVE 테스트 세트 평가 결과 (단위: cm).",
          "*논문 보고 값(62개 영상, arXiv v4). 본 연구는 원본이 손상된 1개를 제외한 61개 영상에서 평가하였다.", mid_after=(3,), vline_after=0))
add(P("Acc-o는 논문 값(0.75)보다 크게 나왔다. 공개 가중치와 직접 학습한 모델이 1.07로 같은 값을 보이므로 모델의 차이가 아니라 평가 계산의 차이로 보인다. 논문은 평가 코드의 오류를 수정하면서 이 값을 0.35에서 0.75로 고쳐 다시 발표했는데, 공개된 평가 코드에서는 물체 이동 가속도만 정규화되지 않은 좌표로 계산된다. 이것이 원인일 가능성이 있으나 아직 확인하지 못하였다. 본 연구의 모델 간 비교는 모두 같은 평가 코드로 계산하였으므로 이 차이의 영향을 받지 않는다."))
add(P("학습 도중의 모델도 확인하였다. 6개 시퀀스에서 CoCoNet 단계까지만 비교했을 때 최종 모델은 공개 가중치보다 물체 회전 오차(37.08°에서 35.77°), 이동 오차(9.72cm에서 8.71cm), CD-o(10.88cm에서 10.19cm)가 모두 조금씩 낮았으며, 1만 step 중간 모델보다도 모든 지표가 좋았다."))
add(H2("6.2. 개선 실험의 정량적 비교"))
add(P("표 5와 표 6은 기준선과 두 개선 실험을 비교한 결과이다. 세 모델은 같은 데이터와 설정으로 학습했으며, 테스트 입력은 모두 원본 FoundationPose 자세이다. 그림 5는 기준선 대비 변화율을 지표별로 나타낸 것이다."))
add(TABLE([["Method", "CD-h ↓", "CD-o ↓", "CD-c ↓", "Rot. (°) ↓", "Transl. ↓", "v2v ↓", "Contact ↑"],
           ["Baseline", "7.76", "12.23", "**9.28**", "**31.19**", "10.62", "8.49", "**0.914**"],
           ["+ Track1+2 data", "**7.75**", "12.25", "9.30", "32.31", "**10.51**", "**8.42**", "0.894"],
           ["+ Loss terms (Ours)", "8.01", "**12.14**", "9.37", "31.61", "10.84", "8.68", "0.913"]],
          [2300, 950, 950, 950, 1100, 1000, 900, 1050], "표 5.", "개선 실험의 정확도 비교 (단위: cm, 회전 오차는 °).",
          "BEHAVE Date03 61개 영상, 접촉 기반 최적화 이후 결과.", vline_after=0))
add(TABLE([["Method", "Acc-o ↓", "Jit-o ↓", "Acc-r ↓", "Jit-r ↓", "Acc-h ↓", "Jit-h ↓"],
           ["Baseline", "1.074", "1.477", "27.96", "46.82", "1.234", "1.875"],
           ["+ Track1+2 data", "1.048", "1.412", "27.16", "45.33", "1.222", "1.851"],
           ["+ Loss terms (Ours)", "**0.975**", "**1.330**", "**26.58**", "**44.42**", "**1.205**", "**1.824**"]],
          [2400, 1100, 1100, 1100, 1100, 1100, 1100], "표 6.", "개선 실험의 부드러움 비교.",
          "-o는 물체 이동(cm), -r은 물체 회전(°), -h는 사람 관절(cm)에 대한 가속도(Acc)·저크(Jit) 오차.", vline_after=0))
add(IMG(f"{FIG}/fig_results.png", 5.6, "그림 5.", "기준선 대비 지표별 변화율.", "왼쪽은 개선, 오른쪽은 악화를 의미한다."))
add(H3("6.2.1. 학습 입력 자세 정제"))
add(P("Track1+2로 정제한 데이터로 학습한 모델은 Chamfer 거리가 기준선과 사실상 같았고(차이 0.02cm 이내), 부드러움 지표는 모두 1~4% 개선되었다. 물체 회전 저크는 61개 영상 중 46개에서 줄었다. 그러나 물체 회전 오차는 1.12° 늘었고 접촉 정확도도 0.914에서 0.894로 낮아졌다. 입력을 깨끗하게 만든 만큼 학습 시와 테스트 시의 입력 분포가 달라졌고, 4.2절에서 본 것처럼 가림 구간의 정제 결과가 원본보다 부정확했던 것이 영향을 준 것으로 보인다."))
add(H3("6.2.2. 시간·접촉 일관성 손실"))
add(P("손실항을 추가한 모델은 모든 부드러움 지표에서 가장 좋은 결과를 보였다. 기준선과 비교하여 물체 이동의 가속도 오차는 9.2%, 저크는 10.0% 줄었고, 물체 회전의 가속도와 저크 오차도 각각 4.9%, 5.1% 줄었다. 회전 저크는 61개 영상 중 51개에서 개선되었다. 손-물체 항의 영향으로 사람 관절의 가속도·저크 오차도 2% 이상 줄었다. 정확도 면에서는 물체 CD가 12.23cm에서 12.14cm로 조금 좋아졌고, 회전 오차 증가도 0.42°로 실험 1보다 작았다."))
add(P("반면 사람 CD는 7.76cm에서 8.01cm로 3.2% 나빠졌다. 손-물체 상대 위치 항은 손목과 물체 중심 사이의 벡터를 맞추므로, 물체를 맞추기 위해 손목, 즉 사람 자세까지 함께 움직이도록 기울기가 전달된다. 이것이 사람 정확도 저하의 원인으로 추정되며, 6.4절에서 언급하는 후속 실험으로 확인할 예정이다."))
add(H2("6.3. 학습 손실 분석"))
add(IMG(f"{FIG}/fig_loss3.png", 5.8, "그림 6.", "세 모델의 학습 손실 곡선.", "추가 손실항을 제외한 기존 손실 기준, 1000 step 이동 평균, 로그 축."))
add(P("그림 6과 같이 세 모델은 모두 안정적으로 수렴하였다. 손실항 모델은 학습 데이터에서 기존 손실이 기준선보다 조금 높게 끝났지만, 검증 데이터의 기존 손실은 0.2314로 기준선(0.2316)과 같았다. 즉 추가한 항이 기존 목표를 해치지 않으면서 일반화되었다."))
add(P("반면 실험 1의 학습 로그에서는 이상한 현상이 보였다. 기준선에서 손실이 순간적으로 튄 경우는 18번이며 모두 평소의 2.2~2.6배 수준으로 회전 항에서 생긴 정상적인 어려운 배치였다. 그러나 실험 1에서는 평소의 30~144배에 이르는 급등이 64번 나타났고 모두 이동 항에서 발생하였다(그림 7). 급등 값이 8가지로 epoch마다 반복되어 특정 클립이 원인임을 알 수 있었고, 이를 추적하여 Track2의 오류를 찾았다. 시퀀스 맨 앞이나 맨 뒤에 붙은 가림 구간은 신뢰할 수 있는 앵커 프레임이 한쪽에만 있어서 3차 스플라인이 보간이 아니라 외삽이 되고, 손 부착마저 실패하면 발산한 값이 그대로 남는다. 이로 인해 7개 구간에서 물체가 40m에서 최대 1,915m 떨어진 위치로 저장되어 있었다. 4.2절의 품질 검사는 중앙값만 보았기 때문에 이 오류를 놓쳤으며, 실험 1의 결과는 이 오류가 섞인 상태에서 얻은 값이다. 다만 급등 직후 50 step의 손실은 급등 전과 거의 같아, 학습 자체는 곧바로 회복되었다."))
add(IMG(f"{REPO}/loss_spike_analysis/out/fig_loss_spikes.png", 5.8, "그림 7.", "학습 손실 급등 분석.", "위는 기준선, 아래는 실험 1이며 빨간 점은 이동 중앙값보다 5σ 이상 큰 step이다."))
add(H2("6.4. 결과 종합"))
add(P("두 실험을 비교하면, 같은 목표라도 데이터를 고치는 것보다 손실 함수에 직접 넣는 것이 더 효과적이었다. 데이터 정제는 정제 결과 자체의 오차와 학습·테스트 입력 분포 차이라는 위험을 함께 가져왔고, 그 과정의 오류도 찾기 어려웠다. 반면 손실항은 입력은 그대로 둔 채 GT를 기준으로 시간 일관성을 학습하므로 정제 오차의 영향을 받지 않았다. 또한 4.4절의 분석처럼 대칭 물체에서는 시간 일관성을 정의할 때 대칭 처리가 반드시 필요하다는 점도 확인하였다."))

# ================= 7. 효율성 =================
add(H1("7. 계산 비용 분석"))
add(H2("7.1. 단계별 처리 시간"))
add(P("표 7은 RTX 3090 기준으로 측정한 파이프라인 단계별 처리 시간이다. 학습 데이터 생성에서는 FoundationPose가 가장 오래 걸렸다. 매 프레임 504개의 자세 후보를 평가하므로 프레임당 약 4.3초가 걸리고, 카메라 4대를 모두 처리하면 시퀀스당 약 8 GPU 시간이 필요하다."))
add(TABLE([["Stage", "Module", "Time"],
           ["Depth", "UniDepth + GT depth alignment", "약 50분 + 21분 / 시퀀스"],
           ["Human", "NLF + depth alignment", "약 8분 + 8분 / 시퀀스"],
           ["Object pose", "FoundationPose (정방향·역방향)", "카메라당 약 2시간"],
           ["Refine + Opt.", "CoCoNet + contact-based optimization", "영상당 약 50분"]],
          [1900, 3900, 3000], "표 7.", "파이프라인 단계별 처리 시간.", "깊이·사람·물체 자세는 BEHAVE 학습 시퀀스(약 1,400프레임), 마지막 행은 테스트 61개 영상을 작업 3개로 나누어 약 17시간에 처리한 값으로 계산.", vline_after=0))
add(H2("7.2. 학습 시간"))
add(TABLE([["Model", "Steps", "GPUs", "Training time"],
           ["CARI4D [1]", "38k", "A100 × 8", "약 38시간"],
           ["Baseline (Ours)", "31.25k", "RTX 3090 × 4", "4일 16시간"],
           ["+ Track1+2 data", "31.25k", "RTX 3090 × 4", "4일 1시간"],
           ["+ Loss terms", "31.25k", "RTX 3090 × 4", "3일 23시간"]],
          [3000, 1500, 2100, 2200], "표 8.", "학습 시간 비교.", "논문 값은 BEHAVE와 HODome을 함께 학습한 결과이다.", mid_after=(1,), vline_after=0))
add(P("추가한 손실항은 이미 계산된 자세와 관절 위치만 사용하므로 학습 시간을 거의 늘리지 않았다. 세 모델의 학습 시간 차이는 손실항보다는 클러스터의 부하와 저장 장치 상태에 따라 달라진 것이다. 추론 시에는 네트워크 구조가 같으므로 추가 비용이 전혀 없다."))

# ================= 8. 결론 =================
add(H1("8. 결론 및 향후 연구"))
add(H2("8.1. 연구 성과"))
add(P("본 연구에서는 단안 RGB 영상 기반 4D 사람-물체 상호작용 복원 방법인 CARI4D를 공개 데모가 아닌 BEHAVE 원본 데이터에서 추론부터 학습까지 재현하였다."))
add(P("추론 재현과 직접 학습한 모델은 각각 CD-c 9.24cm와 9.28cm로 논문 결과(9.23cm)와 일치하였다. 이 과정에서 공개되지 않은 학습 데이터 생성 절차를 구성하고, 프레임 인덱스 오류, 물체 템플릿 원점 불일치, 저장 장치 병목 등 원본 데이터에서만 드러나는 문제들을 해결하였다."))
add(P("또한 물체 자세의 떨림을 줄이기 위해 두 가지 방법을 실험하였다. 학습 입력을 정제하는 방법은 개선 폭이 작았지만, 학습 손실 분석을 통해 정제 과정의 외삽 오류를 찾아냈다. 대칭을 고려한 시간·접촉 손실항은 추론 과정을 바꾸지 않고도 물체 이동의 떨림을 10%, 회전 떨림을 5% 줄였다."))
add(H2("8.2. 기대효과"))
add(P("학술적으로는 CARI4D의 공개되지 않은 학습 절차를 검증 가능한 형태로 재구성하여, CoCoNet을 수정하거나 다른 데이터로 학습하려는 후속 연구의 기반을 마련하였다. 또한 대칭 물체의 시간 일관성 손실을 설계할 때 대칭 처리가 필요하다는 점을 실제 모델 분석으로 보였다. 실용적으로는 학습만으로 결과의 부드러움을 개선하므로, 복원 결과를 애니메이션이나 로봇 학습 데이터로 사용할 때 별도의 후처리 부담을 줄일 수 있다."))
add(H2("8.3. 연구의 한계"))
add(PL(["본 연구는 몇 가지 한계를 가진다.",
        "첫째, 손실항을 추가한 모델은 사람 CD가 3.2% 나빠졌고, 물체 회전 정확도 자체는 개선하지 못하였다.",
        "둘째, HODome 없이 BEHAVE 56개 시퀀스만으로 학습했고, 각 설정을 한 번씩만 학습하여 학습 무작위성에 따른 편차를 측정하지 못하였다.",
        "셋째, 실험 1의 결과에는 외삽 오류가 포함되어 있어 데이터 정제 방법의 효과를 정확히 평가하지 못하였다.",
        "넷째, 평가가 BEHAVE 한 데이터셋에 한정되어 다른 데이터셋이나 실제 촬영 영상에서의 효과는 확인하지 못하였다."]))
add(H2("8.4. 향후 연구 방향"))
add(PL(["향후 연구에서는 다음과 같은 방향으로 확장할 예정이다.",
        "첫째, 손-물체 항이 사람 자세에 전달하는 기울기를 막거나 가중치를 조정하는 실험으로 사람 정확도 저하를 해결할 계획이다.",
        "둘째, 외삽 오류를 수정한 정제 데이터와 손실항을 함께 적용하여 두 방법의 효과가 더해지는지 확인하고자 한다.",
        "셋째, FoundationPose의 뒤집힘, 멈춤, 떨림을 흉내 낸 입력 증강을 추가하여 테스트 입력의 오류에 더 강한 모델을 학습할 예정이다.",
        "넷째, InterCap 등 학습하지 않은 데이터셋과 실제 촬영 영상에서 일반화 성능을 검증할 계획이다.",
        "마지막으로 손 접촉 영역을 더 정밀하게 다루는 방향으로 연구를 확장하고자 한다."]))

# ================= 참고문헌 =================
add(f'<w:p><w:pPr><w:pageBreakBefore/>{SP_AUTO}</w:pPr>{run("참고문헌", 28, True)}</w:p>')
REFS = [
 ("[1] Xie, Xianghui, et al. “CARI4D: Category Agnostic 4D Reconstruction of Human-Object Interaction.” ", "arXiv preprint arXiv:2512.11988", " (2025)."),
 ("[2] Bhatnagar, Bharat Lal, et al. “BEHAVE: Dataset and Method for Tracking Human Object Interactions.” ", "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition", ". 2022."),
 ("[3] Piccinelli, Luigi, et al. “UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler.” ", "arXiv preprint", " (2025)."),
 ("[4] Sárándi, István, and Gerard Pons-Moll. “Neural Localizer Fields for Continuous 3D Human Pose and Shape Estimation.” ", "Advances in Neural Information Processing Systems", " 37 (2024)."),
 ("[5] Tencent Hunyuan3D Team. “Hunyuan3D 2.0: Scaling Diffusion Models for High Resolution Textured 3D Assets Generation.” ", "arXiv preprint arXiv:2501.12202", " (2025)."),
 ("[6] Wen, Bowen, et al. “FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects.” ", "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition", ". 2024."),
 ("[7] Xie, Xianghui, Bharat Lal Bhatnagar, and Gerard Pons-Moll. “Visibility Aware Human-Object Interaction Tracking from Single RGB Camera.” ", "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition", ". 2023."),
 ("[8] Xie, Xianghui, Jan Eric Lenssen, and Gerard Pons-Moll. “InterTrack: Tracking Human Object Interaction without Object Templates.” ", "International Conference on 3D Vision", ". 2025."),
 ("[9] Romero, Javier, Dimitrios Tzionas, and Michael J. Black. “Embodied Hands: Modeling and Capturing Hands and Bodies Together.” ", "ACM Transactions on Graphics", " 36.6 (2017)."),
 ("[10] Wang, He, et al. “Normalized Object Coordinate Space for Category-Level 6D Object Pose and Size Estimation.” ", "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition", ". 2019."),
 ("[11] Savitzky, Abraham, and Marcel J. E. Golay. “Smoothing and Differentiation of Data by Simplified Least Squares Procedures.” ", "Analytical Chemistry", " 36.8 (1964): 1627-1639."),
 ("[12] Loshchilov, Ilya, and Frank Hutter. “Decoupled Weight Decay Regularization.” ", "International Conference on Learning Representations", ". 2019."),
]
for a_, it, c_ in REFS:
    add(f'<w:p><w:pPr><w:spacing w:before="60" w:after="60"/><w:ind w:left="400" w:hanging="400"/></w:pPr>{run(a_, 20)}{run(it, 20, i=True)}{run(c_, 20)}</w:p>')

new_doc = doc[:bstart] + cover + '<w:p><w:r><w:br w:type="page"/></w:r></w:p>' + "".join(B) + sect
open(f"{DST}/word/document.xml", "w", encoding="utf8").write(new_doc)

# media: drop old images of the reference report, add ours
r = open(f"{DST}/word/_rels/document.xml.rels", encoding="utf8").read()
r = re.sub(r'<Relationship [^>]*Target="media/image\d+\.\w+"/>', "", r)
r = r.replace("</Relationships>", "".join(rels) + "</Relationships>")
open(f"{DST}/word/_rels/document.xml.rels", "w", encoding="utf8").write(r)
for f in os.listdir(f"{DST}/word/media"): os.remove(f"{DST}/word/media/{f}")
for p, n in media: shutil.copy(p, f"{DST}/word/media/{n}")
ct = open(f"{DST}/[Content_Types].xml", encoding="utf8").read()
if 'Extension="png"' not in ct:
    ct = ct.replace('<Default Extension="xml"', '<Default Extension="png" ContentType="image/png"/><Default Extension="xml"')
open(f"{DST}/[Content_Types].xml", "w", encoding="utf8").write(ct)
print("blocks", len(B), "images", len(media))
