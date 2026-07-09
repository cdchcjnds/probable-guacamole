# -*- coding: utf-8 -*-
import jieba
import nltk
import time
import os
from rouge_score import rouge_scorer
from nltk.tokenize import word_tokenize

# 检查是否已下载punkt，如果没有则尝试下载（带超时处理）
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    try:
        nltk.download('punkt', timeout=10, quiet=True)
    except:
        print("Warning: punkt download skipped, using fallback tokenizer")
        # 如果下载失败，使用简单的空格分词作为备选
        def word_tokenize(text):
            return text.split()

MATERIALS = {
    "short": [
        {"title": "Tech Breakthrough", "zh": "麻省理工学院的科学家开发了一种新的人工智能系统，可以通过乳腺X光图像提前五年预测乳腺癌，准确率达87%。",
         "en": "MIT scientists developed an AI system predicting breast cancer 5 years early with 87% accuracy using mammograms."},
        {"title": "Economic Policy", "zh": "美联储因担忧经济增长放缓和通胀持续低于2%的目标，宣布将利率下调0.25个百分点。",
         "en": "The Fed cut interest rates by 0.25% due to slowing growth and low inflation."}
    ],
    "normal": [
        {"title": "Climate Report", "zh": "政府间气候变化专门委员会的最新报告警告称，除非立即实施大幅减排，否则到本世纪末全球气温将上升2.7摄氏度，远超《巴黎协定》设定的1.5摄氏度目标。",
         "en": "The IPCC warns global temperatures will rise 2.7°C by 2100, exceeding the 1.5°C Paris target, unless drastic emission cuts happen now."},
        {"title": "Education Reform", "zh": "我们的教育体系必须适应21世纪的需求。我们需要从标准化考试转向以能力为本的学习，强调批判性思维、创造力和协作，而非死记硬背。",
         "en": "Education must shift from standardized tests to competency-based learning, focusing on critical thinking and creativity over memorization."}
    ],
    "long": [
        {"title": "Global Supply Chain", "zh": "疫情暴露了全球供应链的脆弱性。各国政府和企业开始重新评估对单一市场的依赖，推动制造业回流和供应链多元化。然而，这一过程面临高昂的成本和技术工人短缺的挑战，预计需要五到十年的时间才能完成结构性调整。",
         "en": "The pandemic exposed the fragility of global supply chains. Governments and companies are reassessing dependence on single markets, promoting reshoring and diversification. However, this faces high costs and skilled labor shortages, expected to take 5-10 years for structural adjustment."}
    ]
}

def calculate_score(original, user_input, lang='zh'):
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    if lang == 'zh':
        original_tok = ' '.join(jieba.cut(original))
        user_tok = ' '.join(jieba.cut(user_input))
    else:
        original_tok = ' '.join(word_tokenize(original))
        user_tok = ' '.join(word_tokenize(user_input))
    scores = scorer.score(original_tok, user_tok)
    r1 = scores['rouge1'].fmeasure
    r2 = scores['rouge2'].fmeasure
    rl = scores['rougeL'].fmeasure
    total = (r1 * 0.5 + r2 * 0.3 + rl * 0.2) * 100
    return {"rouge1": round(r1 * 100, 2), "rouge2": round(r2 * 100, 2), "rougeL": round(rl * 100, 2), "total": round(total, 2)}

def get_feedback(score_total):
    if score_total >= 85:
        return "[Excellent] Accurate info, natural fluency."
    elif score_total >= 70:
        return "[Good] Core info covered, minor details missing."
    elif score_total >= 60:
        return "[Pass] Main idea correct, but completeness不足."
    else:
        return "[Needs Improvement] Key info missing, avoid literal translation."

history = []

def train_session():
    print("\n" + "="*50)
    print("[Start Paraphrase Training]")
    print("Level: 1.Short(note-taking) 2.Normal 3.Long(no notes)")
    choice = input("Enter level (1/2/3): ")
    level_map = {"1": "short", "2": "normal", "3": "long"}
    level = level_map.get(choice, "short")
    material_list = MATERIALS[level]
    print(f"\n{len(material_list)} materials available:")
    for idx, m in enumerate(material_list):
        print(f"{idx+1}. {m['title']}")
    m_idx = int(input("Select material number: ")) - 1
    material = material_list[m_idx]
    print("\n" + "-"*30)
    print("[Original Text]")
    print(f"ZH: {material['zh']}")
    print(f"EN: {material['en']}")
    input("\nPress Enter to start...")
    user_rep = input("\nEnter your paraphrase (Chinese or English): ")
    lang = 'zh' if any('\u4e00' <= char <= '\u9fff' for char in user_rep) else 'en'
    ref_text = material['zh'] if lang == 'zh' else material['en']
    score_dict = calculate_score(ref_text, user_rep, lang)
    feedback = get_feedback(score_dict['total'])
    record = {"title": material['title'], "level": level, "attempt": 1, "user_input": user_rep, "score": score_dict, "feedback": feedback, "time": time.strftime("%Y-%m-%d %H:%M")}
    history.append(record)
    print("\n" + "="*40)
    print("[Results]")
    print(f"ROUGE-1 (keywords): {score_dict['rouge1']}%")
    print(f"ROUGE-2 (phrases): {score_dict['rouge2']}%")
    print(f"ROUGE-L (structure): {score_dict['rougeL']}%")
    print(f"Total Score: {score_dict['total']}")
    print(f"Feedback: {feedback}")
    print("="*40)
    again = input("\nTry same material again for comparison? (y/n): ").lower()
    if again == 'y':
        print("\nEnter your second paraphrase: ")
        user_rep2 = input()
        lang2 = 'zh' if any('\u4e00' <= char <= '\u9fff' for char in user_rep2) else 'en'
        ref_text2 = material['zh'] if lang2 == 'zh' else material['en']
        score_dict2 = calculate_score(ref_text2, user_rep2, lang2)
        feedback2 = get_feedback(score_dict2['total'])
        record2 = {"title": material['title'], "level": level, "attempt": 2, "user_input": user_rep2, "score": score_dict2, "feedback": feedback2, "time": time.strftime("%Y-%m-%d %H:%M")}
        history.append(record2)
        print("\n" + "="*40)
        print("[Comparison Result]")
        print(f"1st score: {score_dict['total']}")
        print(f"2nd score: {score_dict2['total']}")
        diff = score_dict2['total'] - score_dict['total']
        if diff > 0:
            print(f"Improved by {round(diff, 2)}!")
        elif diff < 0:
            print(f"Decreased by {round(abs(diff), 2)}")
        else:
            print("Same")
        print(f"2nd feedback: {feedback2}")
        print("="*40)

def show_history():
    if not history:
        print("\nNo records yet.")
        return
    print("\n" + "="*50)
    print(f"[All Records] (total {len(history)})")
    for i, rec in enumerate(history):
        print(f"\n--- Record {i+1} ---")
        print(f"Material: {rec['title']} | Score: {rec['score']['total']}")

def show_wrong_questions():
    wrong = [rec for rec in history if rec['score']['total'] < 60]
    if not wrong:
        print("\nNo weak records below 60!")
        return
    print("\n" + "="*50)
    print(f"[Weak Records Review] (total {len(wrong)})")
    for i, rec in enumerate(wrong):
        print(f"\n{i+1}. {rec['title']} | Score: {rec['score']['total']}")
        print(f"Your paraphrase: {rec['user_input'][:50]}")

def main():
    while True:
        print("\n" + "="*30)
        print("Paraphrase Training Agent")
        print("1. Start Training")
        print("2. History")
        print("3. Weak Records Review")
        print("4. Exit")
        print("="*30)
        choice = input("Choose (1-4): ")
        if choice == '1':
            train_session()
        elif choice == '2':
            show_history()
        elif choice == '3':
            show_wrong_questions()
        elif choice == '4':
            print("Goodbye!")
            break
        else:
            print("Invalid input")

if __name__ == "__main__":
    main()