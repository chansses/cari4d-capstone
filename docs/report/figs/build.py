import re, os, shutil, struct, sys
from xml.sax.saxutils import escape

W = os.path.dirname(os.path.abspath(__file__))
SRC = f"{W}/tpl"; DST = f"{W}/out"
FIG = f"{W}/figs"
REPO = "/ceph_data/chanse0727/repos/CARI4D/experiments"
FORM = "/ceph_data/chanse0727/claude_tmp/claude-20483/-ceph-data-chanse0727/062aaf01-8e9c-443f-96b5-affc09f54917/scratchpad/formulas/out"
if os.path.exists(DST): shutil.rmtree(DST)
shutil.copytree(SRC, DST)

doc = open(f"{SRC}/word/document.xml", encoding="utf8").read()
bstart = doc.index("<w:body>") + len("<w:body>")
body = doc[bstart:]
paras = re.findall(r"<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>", body, flags=re.S)
sect = body[body.rindex("<w:sectPr"):]
title_box, title_p, team_p, summary_head = paras[0], paras[1], paras[2], paras[3]

# ---------------- helpers ----------------
def runs(text, size=None, bold=False):
    """**bold** inline markup."""
    out = []
    for i, part in enumerate(re.split(r"\*\*", text)):
        if not part: continue
        b = bold or (i % 2 == 1)
        rpr = '<w:rFonts w:hint="eastAsia"/>' + ("<w:b/><w:bCs/>" if b else "") + \
              (f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>' if size else "")
        out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(part)}</w:t></w:r>')
    return "".join(out)

def P(text):
    return f'<w:p><w:pPr><w:ind w:left="60" w:firstLine="200"/><w:jc w:val="both"/></w:pPr>{runs(text)}</w:p>'
def BLANK(): return '<w:p><w:pPr><w:ind w:left="60" w:firstLine="200"/></w:pPr></w:p>'
def H1(t): return f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>{runs(t)}</w:p>'
def H2(t): return f'<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>{runs(t)}</w:p>'
def H3(t): return f'<w:p><w:pPr><w:pStyle w:val="Heading2"/><w:numPr><w:ilvl w:val="2"/><w:numId w:val="6"/></w:numPr></w:pPr>{runs(t)}</w:p>'
def SUB(t): return f'<w:p><w:pPr><w:pStyle w:val="Subtitle"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="9"/></w:numPr><w:ind w:left="573" w:hanging="403"/></w:pPr>{runs(t, bold=True)}</w:p>'
def BUL(t): return f'<w:p><w:pPr><w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="7"/></w:numPr><w:ind w:leftChars="0" w:left="630" w:hanging="330"/><w:jc w:val="both"/></w:pPr>{runs(t)}</w:p>'
def CAP(t): return f'<w:p><w:pPr><w:spacing w:before="60" w:after="200"/><w:jc w:val="center"/></w:pPr>{runs(t, size=18)}</w:p>'
def TCAP(t): return f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="60"/><w:jc w:val="center"/></w:pPr>{runs(t, size=18, bold=True)}</w:p>'

media, rels, pic_id = [], [], [1000]
def png_size(p):
    b = open(p, "rb").read(24); return struct.unpack(">II", b[16:24])
def IMG(path, width_in, caption=None):
    pic_id[0] += 1; n = pic_id[0]
    name = f"image_{n}.png"; media.append((path, name))
    rid = f"rIdImg{n}"; rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/>')
    w, h = png_size(path); cx = int(width_in * 914400); cy = int(cx * h / w)
    drawing = (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
               f'<wp:docPr id="{n}" name="Picture {n}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
               f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
               f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="{n}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
               f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
               f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
               f'</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')
    keep = "<w:keepNext/>" if caption else ""
    s = f'<w:p><w:pPr>{keep}<w:spacing w:before="120" w:after="0"/><w:jc w:val="center"/></w:pPr>{drawing}</w:p>'
    return s + (CAP(caption) if caption else "")

def TABLE(headers, rows, widths, caption=None, first_left=True):
    total = sum(widths)
    def cell(t, w, head=False, left=False):
        shd = '<w:shd w:val="clear" w:color="auto" w:fill="E7EEF7"/>' if head else ""
        jc = "left" if left else "center"
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:spacing w:before="20" w:after="20"/><w:jc w:val="{jc}"/></w:pPr>{runs(t, size=17, bold=head)}</w:p></w:tc>')
    x = (f'<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
         f'<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr><w:tblGrid>'
         + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>")
    x += '<w:tr><w:trPr><w:tblHeader/></w:trPr>' + "".join(cell(h, w, True) for h, w in zip(headers, widths)) + "</w:tr>"
    for r in rows:
        x += "<w:tr>" + "".join(cell(c, w, False, left=(i == 0 and first_left) or len(c) > 40) for i, (c, w) in enumerate(zip(r, widths))) + "</w:tr>"
    x += "</w:tbl>"
    return (TCAP(caption) if caption else "") + x + '<w:p><w:pPr><w:spacing w:after="120"/></w:pPr></w:p>'

def REF(t):
    return f'<w:p><w:pPr><w:pStyle w:val="BodyText"/><w:ind w:leftChars="28" w:left="308" w:hangingChars="126" w:hanging="252"/></w:pPr>{runs(t, size=20)}</w:p>'

# ---------------- header ----------------
title = title_p
title = re.sub(r"(<w:t[^>]*>)사용자와 교감하는[^<]*(</w:t>)", r"\1단안 RGB 영상 기반 4D 사람–물체 상호작용 복원(CARI4D)의 재현 및 시간·접촉 일관성 개선\2", title)
team = ('<w:p><w:pPr><w:pStyle w:val="NoSpacing"/><w:spacing w:afterLines="0" w:after="240"/><w:ind w:leftChars="0" w:left="0" w:firstLine="200"/><w:jc w:val="center"/></w:pPr>'
        + runs("팀원(참여학생): OOO(OOOO학과)") + "</w:p>")

B = []
add = B.append
add(title_box); add(title); add(team); add(summary_head)
add(P("사람이 물체를 들고, 밀고, 앉는 장면을 단안(monocular) RGB 영상만으로 4차원(3D 형상+시간)으로 복원하는 기술은 AR/VR, 로봇 모방 학습, 애니메이션 제작의 기반이 된다. 본 프로젝트는 최신 방법인 CARI4D[1]의 전체 파이프라인(깊이 추정 → 사람 자세 추정 → 물체 메시 생성 → 6D 물체 자세 추적 → CoCoNet 결합 보정 → 접촉 기반 최적화)을 공개 데모에 의존하지 않고 BEHAVE[2] 원본 데이터에서 처음부터 재현하였다. 추론 재현(Date03 61개 영상)에서 Chamfer 거리 CD-h/CD-o/CD-c = 7.68/12.21/9.24cm를 얻어 논문 값(7.74/12.05/9.23cm)과 일치함을 확인했고, BEHAVE 56개 시퀀스로 CoCoNet을 직접 학습한 기준선 모델도 7.76/12.23/9.28cm로 공개 체크포인트와 같은 수준을 달성하였다. 이어 물체 자세가 가림 구간에서 떨리고 뒤집히는 문제를 줄이기 위해 두 가지 개선을 실험하였다. (1) 학습 입력 자세를 Track1(비가림 구간 평활화)·Track2(가림 구간 손 부착)로 정제한 재학습은 정확도는 그대로이나 부드러움이 소폭(물체 이동 떨림 −4.4%) 개선되었고, 회전 오차는 +1.1° 나빠졌으며 분석 과정에서 스플라인 외삽 버그를 발견하였다. (2) 물체 회전·이동 속도, 손–물체 상대 위치·속도를 맞추는 시간·접촉 손실항 4개를 대칭을 고려하여 설계·추가한 학습은 물체 이동 가속도 −9.2%, 떨림 −10.0%, 회전 떨림 −5.1%로 부드러움을 뚜렷이 개선했으며, 사람 CD는 +3.2% 소폭 악화되었다."))

# ---------------- 1. 서론 ----------------
add(H1("서론"))
add(H2("연구배경"))
add(P("사람은 일상에서 끊임없이 물체와 상호작용한다. 의자를 들어 옮기고, 상자를 밀고, 가방을 멘다. 이러한 사람–물체 상호작용(Human–Object Interaction, HOI)을 영상에서 3차원으로, 그리고 시간에 따라 연속적으로(4D) 복원할 수 있다면 AR/VR 콘텐츠 제작, 로봇이 사람의 시연을 보고 배우는 모방 학습, 스포츠·재활 동작 분석 등에 바로 활용할 수 있다. 그러나 단안 RGB 영상에는 깊이 정보가 없고, 사람의 손과 몸이 물체를 자주 가리며, 처음 보는 물체의 3D 형상도 알 수 없기 때문에 이 문제는 매우 어렵다."))
add(P("CARI4D[1]는 이 문제를 대규모 사전학습 모델(foundation model)들을 조합해 푼다. UniDepth[3]로 미터 단위 깊이를, NLF[4]로 SMPL-H[7] 사람 자세를, Hunyuan3D[5]로 물체 메시를 만들고, FoundationPose[6]로 물체의 6D 자세를 프레임마다 추정한 뒤, 학습된 시공간 보정 네트워크 CoCoNet과 접촉 기반 최적화로 사람과 물체를 함께 다듬는다. 저자는 코드와 체크포인트를 공개했지만, 공개 데모는 마스크와 메시가 미리 만들어진 압축 파일을 사용해 앞 단계 대부분을 건너뛴다. 따라서 실제 데이터에서 파이프라인이 어떻게 동작하는지, 그리고 CoCoNet을 수정·재학습할 수 있는지는 직접 재현하지 않으면 알 수 없다."))
add(P("또한 영상을 직접 확인한 결과, FoundationPose의 물체 자세는 사람이 물체를 가리는 구간에서 크게 흔들리거나 대칭 물체에서 180° 뒤집히는 일이 잦았다. CoCoNet의 원래 손실 함수는 모두 프레임별로 독립적이고 사람과 물체를 따로 다루므로, 이러한 시간적 불연속과 손–물체 관계를 직접 학습하지 못한다는 한계가 있다."))
add(H2("연구 목표"))
add(P("본 프로젝트의 목표는 다음 세 가지이다."))
add(BUL("**추론 재현:** BEHAVE 테스트 세트(Date03)의 원본 영상에서 논문의 6단계 파이프라인을 모두 실행하여 논문 Table 1의 정확도를 재현한다."))
add(BUL("**학습 재현:** 공개되지 않은 학습 데이터 전처리와 CoCoNet 학습을 BEHAVE 학습 시퀀스로 직접 수행해, 공개 체크포인트와 같은 수준의 모델을 얻고 이후 수정·재학습할 수 있는 인프라를 확보한다."))
add(BUL("**개선 실험:** 물체 자세의 떨림·뒤집힘을 줄이기 위해 (1) 학습 데이터 자세 정제(Track1+2), (2) 시간·접촉 일관성 손실항 추가를 각각 같은 조건에서 학습·평가하여 기준선과 비교한다."))
add(H2("기대 효과"))
add(P("첫째, 논문 파이프라인을 원본 데이터에서 끝까지 재현하면서 공개 코드에 숨어 있던 버그와 데이터 불일치(프레임 인덱스 1칸 밀림, 물체 템플릿 원점 미정렬, 체형 파라미터 개수 불일치 등)를 찾아 해결했으므로, 같은 방법을 다른 데이터셋이나 실제 촬영 영상에 적용하려는 연구자에게 검증된 절차를 제공한다. 둘째, 학습 인프라를 확보함으로써 손 접촉 정밀화 같은 후속 연구에서 CoCoNet을 자유롭게 수정·재학습할 수 있다. 셋째, 시간·접촉 손실항은 추론 파이프라인을 바꾸지 않고 학습만으로 결과의 부드러움을 개선하므로, 복원 결과를 애니메이션이나 로봇 학습 데이터로 쓸 때 후처리 부담을 줄일 수 있다."))

# ---------------- 2. 배경 ----------------
add(H1("배경 지식 및 관련 연구"))
add(P("CARI4D는 단안 RGB 영상 한 개를 입력으로 받아, 매 프레임 사람의 SMPL-H 메시와 물체 메시의 6D 자세(회전·이동)를 출력한다. 파이프라인은 크게 (1) 사전학습 모델로 사람·물체의 초기값을 만드는 단계, (2) 학습된 네트워크 CoCoNet이 96프레임 창 단위로 사람과 물체를 함께 보정하는 단계, (3) 2D 키포인트·마스크·접촉 제약을 이용한 최적화 단계로 구성된다. 아래에서 각 구성 요소와 평가 지표를 정리한다."))
add(H3("BEHAVE 데이터셋"))
add(P("BEHAVE[2]는 4대의 Kinect 카메라로 8명이 20종의 물체(의자, 상자, 가방, 요가매트, 쓰레기통, 모니터 등)와 상호작용하는 장면을 촬영한 데이터셋으로, 프레임마다 사람의 SMPL-H 파라미터와 물체의 GT 자세 및 접촉 정보를 제공한다. 공식 분할은 Date01/02/04–07을 학습용(231개 시퀀스), Date03을 테스트용으로 사용한다. 본 프로젝트는 Date03 중 원본이 손상된 1개를 제외한 61개 영상으로 평가하고, 학습에는 공식 학습 분할에서 고른 56개 시퀀스(splits/behave-train-subset56)를 사용하였다. 논문은 BEHAVE와 HODome을 함께 학습했으나 HODome 데이터는 확보하지 못해 BEHAVE만 사용하였다."))
add(H3("사전학습 기반 모델"))
add(BUL("**UniDepth[3]:** 단일 영상에서 카메라 내부 파라미터와 미터 단위 깊이를 함께 추정한다. 학습 데이터 전처리에서는 GT 깊이에 맞춰 정렬(align_monodmap)한다."))
add(BUL("**NLF[4]:** 사람의 3D 표면 점을 연속적으로 추정한 뒤 SMPL-H 파라미터로 맞춘다. 결과를 UniDepth 깊이에 정렬하여 사람의 절대 위치를 얻는다."))
add(BUL("**Hunyuan3D[5]:** 물체가 보이는 영상 한 장에서 텍스처가 있는 3D 메시를 생성한다. 생성 메시는 크기를 알 수 없으므로 FoundationPose를 반복 실행하며 스케일을 탐색한다."))
add(BUL("**FoundationPose(FP)[6]:** 처음 보는 물체의 메시와 RGB-D 입력으로 6D 자세를 추정한다. CARI4D는 매 프레임 후보 504개를 점수화해 자세를 고르며, 가림이 심하거나 대칭인 물체에서는 오차가 커진다."))
add(H3("CoCoNet과 원래 손실 함수"))
add(P("CoCoNet은 FP 물체 자세와 NLF 사람 자세를 렌더링한 입력(RGB, 마스크, 깊이)과 자세 파라미터를 받아 96프레임 창 단위의 트랜스포머로 사람·물체 자세의 보정량과 손 접촉 확률을 출력한다. 공개 설정(cari4d-release.yml)의 손실 함수는 물체의 상대 회전·이동 L1(대칭 GT 중 최솟값, 가중치 0.8/1), 절대 회전 6D 표현(대칭 최솟값, 0.25), 사람 회전·이동 보정(1/1), 관절 위치(2), 체형(0.1), 손 접촉 이진 교차 엔트로피로 구성된다. 속도 손실(w_velo)은 구현은 있으나 0으로 꺼져 있다. 즉 **모든 항이 프레임별로 독립이고 사람과 물체를 따로 다룬다.**"))
add(H3("평가 지표"))
add(P("평가는 공식 스크립트(eval_normalize.py, align2gt 모드)를 사용한다. 예측과 GT를 정렬한 뒤 사람·물체·결합 메시의 Chamfer 거리(CD-h, CD-o, CD-c, cm), 물체 회전 오차(°)와 이동 오차(cm), 사람 정점 오차 v2v(cm)를 계산한다. 시간적 부드러움은 물체·사람 이동의 가속도(acc)와 저크(jitter) 오차로 측정하며, 회전의 부드러움을 보기 위해 회전 가속도·저크(acc_or, jitter_or, °)를 같은 방식으로 추가 계산하였다. 모든 지표는 낮을수록 좋다."))
add(H3("기존 연구 문제점 및 해결 방안"))
add(P("재현 과정에서 확인한 CARI4D의 한계는 두 가지이다. 첫째, **입력 물체 자세의 품질**이다. FP는 프레임마다 독립적으로 자세를 고르므로 사람이 물체를 가리는 구간에서 자세가 튀고, 상자·쓰레기통처럼 대칭인 물체는 180° 뒤집힌 해를 자주 고른다. 학습 데이터 56개 시퀀스의 FP 회전 오차를 GT와 비교한 결과, 잘 잡힌 의자는 중앙값 2.4–4.8°였지만 가방은 14–21°였고 90° 이상 틀린 프레임이 21–33%에 달했다. 둘째, **손실 함수의 시간·관계 정보 부족**이다. 원래 손실은 프레임별·대상별로 독립이어서 프레임 사이의 회전 변화나 손에 들린 물체가 손과 함께 움직여야 한다는 사실을 직접 가르치지 않는다."))
add(P("이를 해결하기 위해 다음 두 가지 접근을 각각 독립된 실험으로 설계하였다."))
add(BUL("**학습 데이터 정제 (실험 1, Track1+2):** FP 자세 중 잘 보이는 구간(visibility ≥ 0.5)은 이상 점프를 제거하고 Savitzky–Golay 필터[8]로 평활화(Track1)하고, 가려진 구간은 손목에 물체를 강체로 부착한 것으로 보고 손을 따라 옮기며, 실패하면 양쪽 앵커 프레임 사이를 3차 스플라인으로 보간(Track2)한다. 정제한 자세로 학습 입력을 다시 만들어 CoCoNet을 재학습한다."))
add(BUL("**시간·접촉 손실항 추가 (실험 2):** 같은 목표를 데이터가 아닌 학습 목적 함수에 넣는다. 물체 회전·이동의 프레임 간 변화량과, 접촉 중 손목에서 본 물체의 상대 위치·속도를 GT와 맞추는 4개 항을 추가한다. 대칭 물체에서 눈에 보이지 않는 대칭해 전환에 벌점을 주지 않도록 회전 속도 항에 대칭 회전을 고려한다."))
add(P("두 실험 모두 테스트 시에는 정제하지 않은 원본 FP를 입력으로 사용하여, 추론 파이프라인을 바꾸지 않고 학습만으로 개선되는지를 평가하였다."))

# ---------------- 3. 추진 내용 ----------------
add(H1("추진 내용"))
add(H2("팀 구성 및 역할"))
add(TABLE(["이름", "역할", "수행업무"],
          [["OOO", "팀장", "논문 분석, 추론 파이프라인 재현(Date03 61개), 학습 데이터 전처리 자동화(56개), 학습 인프라 구축·디버깅, Track1+2 데이터 정제, 손실항 설계·구현, 학습 3회(기준선·실험 1·실험 2) 및 61개 평가, 결과 분석·보고서 작성"]],
          [1171, 1418, 6000], first_left=False))
add(H2("전체 시스템 구성"))
add(P("그림 1은 전체 구성을 보여준다. 위쪽은 영상 하나를 처리하는 CARI4D 추론 파이프라인이고, 아래쪽은 본 프로젝트에서 구축한 학습·실험 구조이다. 학습 시퀀스 56개에 추론과 같은 1–5단계 전처리를 적용해 CoCoNet 학습 입력(render h5, 시퀀스당 약 16GB)을 만들고, 같은 데이터·같은 설정으로 기준선, 실험 1, 실험 2 모델을 각각 31.25k step 학습한 뒤 Date03 61개 영상에서 5·6단계까지 실행해 비교하였다."))
add(IMG(f"{FIG}/fig_pipeline.png", 6.1, "그림 1. 전체 시스템 구성: CARI4D 추론 파이프라인(위)과 본 프로젝트의 학습·실험 구조(아래)"))
add(TABLE(["단계", "모듈", "입력 → 출력", "실측 소요 시간"],
          [["1", "마스크 패킹", "BEHAVE 마스크 PNG → h5", "CPU, 수 분"],
           ["2", "UniDepth (+GT 깊이 정렬)", "RGB → 미터 깊이", "약 50분 + 21분 / 시퀀스"],
           ["3", "NLF → 깊이 정렬", "RGB → SMPL-H 자세", "약 8분 + 8분 / 시퀀스"],
           ["4", "Hunyuan3D + 스케일 + FoundationPose", "영상·메시 → 6D 물체 자세", "FP 카메라당 약 2시간 (가장 긺)"],
           ["5", "CoCoNet (run_horefine.py)", "렌더 입력 → 보정 자세·접촉", "GPU 수 분 / 영상"],
           ["6", "접촉 기반 최적화 (opt_refineout.py)", "보정 자세 + Sapiens 키포인트[10] → 최종", "GPU 수십 분 / 영상"]],
          [700, 2700, 3000, 2600], caption="표 1. 파이프라인 단계별 모듈과 실측 소요 시간 (RTX 3090 기준)"))
add(P("개발·실험 환경은 학교 GPU 클러스터(aurora)의 RTX 3090 4장, Slurm 작업 스케줄러, Singularity 컨테이너(cari4d.sif, PyTorch·pytorch3d·nvdiffrast 포함)이다. 저장 공간은 Ceph(사용자 한도 1.3TiB)와 NAS(/data)를 함께 사용했으며, 학습 입력과 체크포인트(200 step마다 저장)는 NAS에 두었다. 저장소 원본 코드는 거의 수정하지 않고 래퍼 스크립트와 컨테이너 경로 연결(bind)로 문제를 해결하여 원 논문 코드와의 차이를 최소화하였다."))
add(H2("실험 시나리오 및 진행 일정"))
add(P("모든 작업은 '한 단계 실행 → 수치로 검증 → 다음 단계' 순서로 진행했다. 추론 재현으로 파이프라인이 논문 수준인지 먼저 확인하고, 같은 파이프라인으로 학습 데이터를 만든 뒤 기준선 모델이 공개 체크포인트와 같은 성능을 내는지 확인한 다음에만 개선 실험을 진행하였다. 개선 실험은 한 번에 한 가지 요인만 바꾸었다(실험 1은 학습 입력 자세만, 실험 2는 손실 함수만). 그림 2는 실제 진행 일정이다."))
add(IMG(f"{FIG}/fig_timeline.png", 6.0, "그림 2. 프로젝트 진행 일정 (2026년 8월–11월)"))
add(H2("핵심 기능 개발"))
add(SUB("추론 파이프라인 재현 (Date03 61개 영상)"))
add(P("BEHAVE Date03의 62개 영상에 6단계를 모두 실행하는 재개 가능한 배치 스크립트(run_date03_batch.py)를 작성했다. 출력 파일이 이미 있으면 건너뛰고, 실제로 사용 중인 GPU를 확인해 빈 GPU에 순서대로 배정한다. 원본이 손상된 1개를 제외한 61개를 완료했고, 이 과정에서 영상 프레임이 1장씩 밀려 읽히는 버그(video_reader.py), 텍스처 없는 메시가 생성되면 다음 단계가 실패하는 문제 등을 찾아 수정하였다."))
add(SUB("학습 데이터 전처리 자동화 (56개 시퀀스)"))
add(P("논문은 학습 데이터 생성 절차를 공개하지 않아, 추론 파이프라인의 1–4단계를 학습 시퀀스의 4개 카메라 각각에 적용하고 GT 대비 FP 품질을 검사한 뒤 CoCoNet 입력(render h5)을 만드는 과정을 직접 구성했다. 단계별 Slurm 작업을 제출·대기·재시도하는 자동 실행기(runner v1→v4)를 만들어 56개를 약 1주일 동안 3개 흐름으로 병렬 처리했다. 결과는 학습 예제 54,740개, 약 1.5TB이다. 저자와 같은 물체(chairblack_lift)에서 FP 회전 오차 중앙값 2.4–4.8°로 저자 예제(2.1–3.6°)와 같은 수준임을 확인해 전처리가 올바름을 검증하였다."))
add(SUB("학습 인프라 안정화"))
add(P("논문 설정(AdamW[9], 학습률 1e-4, 창 길이 96, 유효 배치 16)을 RTX 3090 4장에 맞춰 GPU당 배치 2 × 4 GPU × 기울기 누적 2로 구성했다. 첫 학습은 예상(7.5초/step)보다 훨씬 느린 26초/step이었는데, 원인은 NAS에 흩어져 저장된 render h5의 무작위 읽기였다(99MB 클립이 1.14GB 범위에 흩어짐). 56개 파일을 클립 단위로 재배치해 해시로 검증한 결과 첫 읽기 시간이 59초에서 10.6초로 줄었다. 이 밖에 체크포인트 재개 시 4개 프로세스가 모두 GPU 0에 체크포인트를 올리는 메모리 부족, 데이터로더 메모리 증가로 인한 작업 강제 종료 등을 차례로 해결해 약 19초/step으로 안정화하였다. accelerate 라이브러리가 프로세스 수만큼 스케줄러를 진행시키는 점을 확인해 4 GPU에서 31.25k step(공개 체크포인트 step031397과 같은 길이)으로 학습하였다."))
add(SUB("실험 1: Track1+2 학습 데이터 정제"))
add(P("학습 56개 × 4카메라(224개) FP 자세에 Track1+2를 적용했다. 그림 3은 Track1의 효과를 보여준다. 원본 FP(빨강)는 프레임마다 회전이 최대 10° 이상 튀지만, Track1(초록)은 GT(파랑)와 비슷한 매끄러운 궤적을 만든다. 224개 전체에서 회전 가속도 오차는 35°→18°, 저크는 61°→30°로 줄었다. 반면 가림 구간(Track2)은 대칭을 고려한 회전 오차 중앙값이 19°→41°로 오히려 나빠졌는데, 학습 데이터는 가림 비율이 높고(가방 59–72%) 그 구간의 원본 FP가 이미 꽤 정확했기 때문이다. 사용자 결정에 따라 두 트랙을 모두 적용한 데이터로 render h5를 다시 만들고 기준선과 같은 설정으로 처음부터 재학습하였다."))
add(IMG(f"{REPO}/track1_track2_reproduction/track1_filmstrip/Date03_Sub03_chairblack_lift_f1113_n8_s1.png", 6.0, "그림 3. Track1 평활화 예시 (chairblack_lift, 1113–1120프레임). 위부터 원본 FP, Track1, GT, 윤곽 비교, 아래는 프레임 간 회전·이동 변화량"))
add(SUB("실험 2: 시간·접촉 일관성 손실항"))
add(P("저장소 파일을 수정하지 않도록 Trainer와 Config를 상속한 trainer_ext.py에 4개 손실항을 구현했다(기본값 0). 전체 손실은 식 (1)이며 λ1–λ4 = 1, 1, 0.2, 0.3이다. 모든 항은 추론 시와 같은 방식(use_intermediate)으로 계산한 절대 물체 자세 R̂, t̂에 적용하며, 학습 데이터는 기준선과 같은 원본 FP를 사용한다."))
add(IMG(f"{FORM}/total.png", 4.8, "식 (1) 전체 손실"))
add(BUL("**① 회전 속도 항 (식 2):** 예측한 한 프레임 동안의 회전 변화 R̂ₜ₊₁R̂ₜᵀ를 GT 회전 변화와 행렬 L1 거리로 비교한다. 물체 대칭 회전 Sₖ 중 가장 잘 맞는 것을 고르므로 대칭해끼리 바뀌는 것에는 벌점이 없다. mₜ는 두 프레임이 모두 유효할 때만 1이다."))
add(IMG(f"{FORM}/rvelo.png", 4.6, "식 (2) 회전 속도 항"))
add(BUL("**② 이동 속도 항 (식 3):** 물체 중심의 프레임 간 이동량을 GT 이동량과 L1으로 맞춰 정지한 물체의 떨림을 직접 억제한다. 원래 코드의 w_velo와 달리 프레임 마스크를 적용하였다."))
add(IMG(f"{FORM}/tvelo.png", 4.3, "식 (3) 이동 속도 항"))
add(BUL("**③ 손–물체 상대 위치 항 (식 4–5):** GT에서 손이 물체에 닿은 프레임(cₜ,ⱼ)에서만 손목 관절 j(SMPL-H 20, 21)에서 물체 중심까지의 벡터 dₜ,ⱼ를 GT와 맞춘다. FP visibility vₜ가 낮을수록(가려질수록) 최대 2배 가중(α = 1)하여 Track2의 '손에 붙여 따라간다'는 아이디어를 손실로 옮겼다."))
add(IMG(f"{FORM}/hoi_def.png", 5.2, None)); add(IMG(f"{FORM}/hoi.png", 3.0, "식 (4)–(5) 손–물체 상대 위치 항과 정의"))
add(BUL("**④ 손–물체 상대 속도 항 (식 6):** 두 프레임 연속 접촉일 때 상대 위치의 변화량을 GT와 맞춘다. 위치가 조금 틀려도 손과 물체가 함께 움직이도록 한다."))
add(IMG(f"{FORM}/hoiv.png", 5.6, "식 (6) 손–물체 상대 속도 항"))
add(P("본 학습 전에 기준선 모델을 분석하여 처음 설계한 회전 속도 항(Sₖ 없음)의 문제를 발견했다. 기준선 모델은 프레임별 대칭 고려 회전 오차 중앙값이 0.6°로 작은데도 프레임 간 회전 변화 오차는 평균 15.2°(검증 시퀀스 boxlong 52.3°)였다. 대칭을 고려하면 이 값이 3.8°(2.1°)로 떨어지므로, 모델이 프레임마다 서로 다른 대칭해를 고르고 있었던 것이다. 대칭을 고려하지 않으면 눈에 보이지 않는 이 전환에 벌점을 주게 되므로 식 (2)처럼 대칭 회전에 대한 최솟값을 취하도록 수정하였다(물체당 평균 70개 대칭 회전). 2시간 짧은 시험 학습으로 NaN·메모리 문제가 없고 각 항의 기울기 크기가 기존 손실 대비 0.2–2.4배로 적당함을 확인한 뒤 본 학습을 진행하였다."))
add(H2("이슈 및 대응"))
add(TABLE(["문제", "영향", "대응"],
          [["영상 프레임 인덱스 1칸 밀림 (VideoController)", "지연 읽기한 모든 프레임이 1장씩 어긋남", "video_reader.py 수정"],
           ["Hunyuan3D가 텍스처 없는 메시 생성", "이후 단계 실패", "add_dummy_texture.py 추가"],
           ["공개 BEHAVE 물체 템플릿 원점 미정렬", "20개 중 14개가 0.9–1.4m 어긋나 FP·렌더 오류", "중심 정렬 템플릿(objects_centered) 생성 후 전 단계 연결"],
           ["NLF 체형 파라미터 16개 vs 학습 로더 10개", "학습 데이터 로드 불일치", "num_betas=10으로 정렬 재실행, render 재생성"],
           ["마스크·GT가 영상보다 먼저 끝남 / 첫 프레임 깊이 없음", "FP 작업 비정상 종료", "래퍼에서 FP 범위를 GT 구간으로 제한, 예외 처리"],
           ["NAS에 흩어진 render h5 무작위 읽기", "학습 26초/step, NFS 정지 시 통신 시간 초과", "56개 h5 클립 단위 재배치(해시 검증): 첫 읽기 59→10.6초"],
           ["체크포인트 재개 시 GPU 0 메모리 부족, 데이터로더 메모리 증가", "학습 작업 반복 종료", "체크포인트 CPU 변환 후 재개, worker 수 조정, 메모리 210G"],
           ["실험 1 학습 손실이 30–144배 튀는 현상", "특정 클립이 학습을 방해", "원인 분석: Track2 스플라인 외삽 버그 (4장 3절)"],
           ["처음 설계한 회전 속도 항이 대칭 물체에서 잘못된 벌점", "기준선도 프레임 간 회전 오차 15°로 측정됨", "대칭 회전 최솟값을 취하도록 수정(obj_rvelo_symm)"]],
          [2900, 2800, 3300], caption="표 2. 주요 이슈와 대응"))

# ---------------- 4. 결과 ----------------
add(H1("결과"))
add(H2("추론 및 학습 재현 결과"))
add(P("표 3은 Date03 61개 영상에서의 정확도이다. 공개 체크포인트로 우리 파이프라인을 실행한 결과와 우리가 직접 학습한 기준선 모델 모두 논문 Table 1(arXiv v3/v4)과 0.2cm 이내로 일치한다. 학습 데이터가 논문(BEHAVE+HODome)보다 적은 BEHAVE 56개임에도 같은 수준을 얻어, 전처리부터 학습까지의 재현이 성공했음을 확인하였다."))
add(TABLE(["지표 (cm, 낮을수록 좋음)", "논문 Table 1", "공개 ckpt (재현 파이프라인)", "우리 학습 기준선"],
          [["CD-h (사람)", "7.74", "7.68", "7.76"],
           ["CD-o (물체)", "12.05", "12.21", "12.23"],
           ["CD-c (결합)", "9.23", "9.24", "9.28"],
           ["acc 물체 이동", "–", "1.065", "1.074"],
           ["jitter 물체 이동", "–", "1.45", "1.48"],
           ["acc 사람 관절", "–", "1.19", "1.23"]],
          [2900, 1800, 2400, 1900], caption="표 3. 추론·학습 재현 결과 (BEHAVE Date03 61개, 6단계 후)"))
add(P("학습 중간과 최종 모델을 6개 시퀀스에서 5단계(CoCoNet)까지만 비교한 결과에서도, 최종 기준선 모델은 공개 체크포인트 대비 물체 회전 오차 37.08→35.77°, 이동 오차 9.72→8.71cm, CD-o 10.88→10.19cm, CD-h 5.99→5.64cm로 오히려 조금 나았다. 그림 4는 세 모델의 학습 손실 곡선이다(추가 손실항을 제외한 기존 손실 기준). 세 모델 모두 정상적으로 수렴했으며, 학습 시간은 기준선 4일 16시간, 실험 1 4일 1시간, 실험 2 3일 23시간이었다."))
add(IMG(f"{FIG}/fig_loss3.png", 6.0, "그림 4. CoCoNet 학습 손실 곡선 (1000 step 이동 평균, 로그 축)"))
add(H2("실험 결과 비교"))
add(P("표 4와 그림 5는 기준선, 실험 1(Track1+2 데이터), 실험 2(손실항)의 61개 영상 결과이다. 세 모델 모두 같은 56개 시퀀스로 31.25k step 학습했고, 테스트 입력은 모두 원본 FP이다."))
add(TABLE(["지표 (낮을수록 좋음)", "기준선", "실험 1 Track1+2", "실험 2 손실항"],
          [["CD-h 사람 (cm)", "7.76", "7.75", "8.01"],
           ["CD-o 물체 (cm)", "12.23", "12.25", "**12.14**"],
           ["CD-c 결합 (cm)", "9.28", "9.30", "9.37"],
           ["물체 회전 오차 (°)", "**31.19**", "32.31", "31.61"],
           ["물체 이동 오차 (cm)", "10.62", "**10.51**", "10.84"],
           ["사람 v2v (cm)", "8.49", "**8.42**", "8.68"],
           ["acc 물체 이동 (cm)", "1.074", "1.048", "**0.975**"],
           ["jitter 물체 이동 (cm)", "1.477", "1.412", "**1.330**"],
           ["acc 물체 회전 (°)", "27.96", "27.16", "**26.58**"],
           ["jitter 물체 회전 (°)", "46.82", "45.33", "**44.42**"],
           ["acc 사람 관절 (cm)", "1.234", "1.222", "**1.205**"],
           ["jitter 사람 관절 (cm)", "1.875", "1.851", "**1.824**"],
           ["접촉 정확도 (높을수록 좋음)", "**0.914**", "0.894", "0.913"]],
          [3100, 1900, 2000, 2000], caption="표 4. 기준선과 두 개선 실험 비교 (Date03 61개, 6단계 후, 굵은 글씨는 최고값)"))
add(IMG(f"{FIG}/fig_results.png", 5.8, "그림 5. 기준선 대비 변화율 (왼쪽이 개선, 오른쪽이 악화)"))
add(H3("실험 1: Track1+2 데이터 정제"))
add(P("정확도(CD)는 기준선과 사실상 같고(±0.02cm), 부드러움은 모든 지표에서 1–4% 개선되었다(물체 이동 jitter −4.4%, 회전 jitter −3.2%, 61개 중 46개 영상에서 회전 jitter 개선). 그러나 물체 회전 오차가 +1.12° 나빠지고 접촉 정확도도 0.914→0.894로 떨어졌다. 즉 데이터 정제로 얻은 이득은 작았다."))
add(P("원인을 찾기 위해 학습 로그를 분석한 결과, 기준선의 손실 급등은 18개, 모두 중앙값의 2.2–2.6배로 회전 항에서 생긴 정상적인 어려운 배치였지만, 실험 1에서는 30–144배에 이르는 거대한 급등이 64회 나타났고 모두 이동 항에서 발생했다(그림 6). 급등 값이 8가지로 epoch마다 반복되어 특정 클립이 원인임을 추적했고, **Track2의 데이터 버그**를 발견했다. 시퀀스 맨 앞이나 맨 뒤에 붙은 가림 구간은 앵커 프레임이 한쪽에만 있어 3차 스플라인이 보간이 아닌 외삽이 되고, 손 부착도 실패해 발산한 값이 그대로 남은 것이다. 7개 구간에서 물체가 40–1915m 떨어진 위치로 저장되어 있었다(최대 Date01_Sub01_tablesmall_move 카메라 3, 0–53프레임). 검증 요약을 중앙값 기준으로만 보아 놓친 것으로, 실험 1의 결과는 이 버그가 섞인 상태의 값이다. 다만 급등 후 50 step의 손실은 급등 전과 거의 같아 학습 자체는 회복되었다."))
add(IMG(f"{REPO}/loss_spike_analysis/out/fig_loss_spikes.png", 6.0, "그림 6. 학습 손실 급등 분석: 기준선(위) 18개, 실험 1(아래) 236개 (빨간 점 = 이동 중앙값 + 5σ 초과)"))
add(H3("실험 2: 시간·접촉 일관성 손실항"))
add(P("손실항을 추가한 모델은 부드러움 지표 전부에서 가장 좋았다. 물체 이동 가속도 −9.2%, 저크 −10.0%, 물체 회전 가속도 −4.9%(61개 중 50개 영상 개선), 회전 저크 −5.1%(51개 개선)이며, 손–물체 항의 영향으로 사람 관절의 가속도·저크도 2.4–2.7% 줄었다. 물체 CD도 12.23→12.14cm로 조금 좋아졌고, 회전 오차 증가는 +0.42°로 실험 1(+1.12°)보다 작았다. 반면 사람 CD는 7.76→8.01cm(+3.2%), v2v는 8.49→8.68cm로 소폭 나빠졌다. 손–물체 상대 위치 항이 물체에 맞추기 위해 손목, 즉 사람 자세도 함께 움직이게 만든 것으로 보인다. 같은 이유로 학습 데이터에서의 상대 회전 손실은 기준선보다 높았지만(0.120 vs 0.067), 검증 데이터의 기존 손실은 0.2314로 기준선(0.2316)과 같아 과적합 없이 일반화되었다."))

# ---------------- 5. 결론 ----------------
add(H1("결론"))
add(P("본 프로젝트는 단안 RGB 영상 기반 4D 사람–물체 상호작용 복원 방법인 CARI4D를 공개 데모가 아닌 BEHAVE 원본 데이터에서 추론부터 학습까지 전부 재현하였다. 추론 재현(CD-c 9.24cm)과 직접 학습한 기준선(9.28cm) 모두 논문 값(9.23cm)과 일치했으며, 이 과정에서 프레임 인덱스 밀림, 물체 템플릿 원점 미정렬, 체형 파라미터 불일치, 저장 장치 읽기 병목 등 논문에 드러나지 않은 문제들을 찾아 해결하였다. 공개되지 않은 학습 데이터 생성 절차를 자동화된 형태로 재구성하여, 앞으로 CoCoNet을 수정·재학습하는 연구를 바로 진행할 수 있는 기반을 마련하였다."))
add(P("물체 자세의 떨림과 뒤집힘을 줄이기 위한 두 실험에서는 같은 목표라도 데이터를 고치는 것보다 손실 함수에 직접 넣는 것이 더 효과적이었다. 학습 입력 자세를 정제한 실험 1은 부드러움이 1–4% 개선되는 데 그쳤고 회전 오차는 나빠졌으며, 그 원인 중 하나로 스플라인 외삽 버그를 찾았다. 반면 대칭을 고려한 시간·접촉 손실항을 추가한 실험 2는 추론 파이프라인을 전혀 바꾸지 않고도 물체 이동 떨림을 10%, 회전 떨림을 5% 줄였고 물체 CD도 소폭 개선하였다. 또한 기준선 모델이 프레임마다 서로 다른 대칭해를 고른다는 분석은, 대칭 물체의 시간 일관성 손실을 설계할 때 대칭 처리가 필수임을 보여준다."))
add(P("한계도 분명하다. 실험 2는 사람 CD를 3.2% 악화시켰고, 회전 정확도 자체는 개선하지 못했다. 또한 HODome 없이 BEHAVE 56개 시퀀스만 사용했고, 각 설정을 한 번씩만 학습해 무작위성에 따른 편차를 측정하지 못했다. 향후에는 (1) 손–물체 항이 사람 자세에 주는 기울기를 막거나 가중치를 조정하는 ablation으로 사람 정확도 저하를 해소하고, (2) 외삽 버그를 고친 Track 데이터와 손실항을 함께 적용하며, (3) FP의 180° 뒤집힘·멈춤을 흉내 낸 입력 증강을 추가하고, (4) 최종적으로 손 접촉 정밀화로 확장할 계획이다."))
add(BLANK())

# ---------------- references ----------------
add(f'<w:p><w:pPr><w:pStyle w:val="BodyText"/><w:ind w:leftChars="0" w:left="0" w:firstLineChars="0" w:firstLine="0"/></w:pPr>{runs("참고문헌", size=20)}</w:p>')
for r in [
    "[1] CARI4D, arXiv preprint arXiv:2512.11988, v4, 2026. (공식 코드 및 체크포인트 cari4d-release 사용)",
    "[2] B. L. Bhatnagar, X. Xie, I. Petrov, C. Sminchisescu, C. Theobalt and G. Pons-Moll, \"BEHAVE: Dataset and Method for Tracking Human Object Interactions,\" Proc. IEEE/CVF CVPR, 2022.",
    "[3] L. Piccinelli, Y.-H. Yang, C. Sakaridis, M. Segu, S. Li, L. Van Gool and F. Yu, \"UniDepth: Universal Monocular Metric Depth Estimation,\" Proc. IEEE/CVF CVPR, 2024.",
    "[4] I. Sárándi and G. Pons-Moll, \"Neural Localizer Fields for Continuous 3D Human Pose and Shape Estimation,\" Advances in NeurIPS, 2024.",
    "[5] Tencent Hunyuan3D Team, \"Hunyuan3D 2.0: Scaling Diffusion Models for High Resolution Textured 3D Assets Generation,\" arXiv preprint arXiv:2501.12202, 2025.",
    "[6] B. Wen, W. Yang, J. Kautz and S. Birchfield, \"FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects,\" Proc. IEEE/CVF CVPR, 2024.",
    "[7] J. Romero, D. Tzionas and M. J. Black, \"Embodied Hands: Modeling and Capturing Hands and Bodies Together,\" ACM Transactions on Graphics (SIGGRAPH Asia), 2017.",
    "[8] A. Savitzky and M. J. E. Golay, \"Smoothing and Differentiation of Data by Simplified Least Squares Procedures,\" Analytical Chemistry, vol. 36, no. 8, pp. 1627-1639, 1964.",
    "[9] I. Loshchilov and F. Hutter, \"Decoupled Weight Decay Regularization,\" Proc. ICLR, 2019.",
    "[10] R. Khirodkar, T. Bagautdinov, J. Martinez, S. Zhaoen, A. James, P. Selednik, S. Anderson and S. Saito, \"Sapiens: Foundation for Human Vision Models,\" Proc. ECCV, 2024."]:
    add(REF(r))

new_doc = doc[:bstart] + "".join(B) + sect
open(f"{DST}/word/document.xml", "w", encoding="utf8").write(new_doc)

os.makedirs(f"{DST}/word/media", exist_ok=True)
for p, n in media: shutil.copy(p, f"{DST}/word/media/{n}")
r = open(f"{DST}/word/_rels/document.xml.rels", encoding="utf8").read()
r = r.replace("</Relationships>", "".join(rels) + "</Relationships>")
open(f"{DST}/word/_rels/document.xml.rels", "w", encoding="utf8").write(r)
ct = open(f"{DST}/[Content_Types].xml", encoding="utf8").read()
if 'Extension="png"' not in ct:
    ct = ct.replace('<Default Extension="xml"', '<Default Extension="png" ContentType="image/png"/><Default Extension="xml"')
open(f"{DST}/[Content_Types].xml", "w", encoding="utf8").write(ct)
print("paragraph blocks", len(B), "images", len(media))
