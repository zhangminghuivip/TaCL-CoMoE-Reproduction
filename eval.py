import argparse
import json
from collections import Counter
from pathlib import Path

# def evaluate_hate_detection(file1_path='a.json', file2_path='b.json'):
#     # 下载必要资源
#     nltk.download('punkt')
#     nltk.download('wordnet')
#     nltk.download('omw-1.4')
#
#     rouge_scr = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
#     cc = SmoothingFunction()
#
#     with open(file1_path, 'r', encoding='utf-8') as f:
#         data_pred = [json.loads(line) for line in f]
#     with open(file2_path, 'r', encoding='utf-8') as f:
#         data_true = [json.loads(line) for line in f]
#
#     assert len(data_pred) == len(data_true), "预测和真实数据长度不一致"
#
#     y_true = []
#     y_pred = []
#     explanation_true = []
#     explanation_pred = []
#
#     for item_pred, item_true in zip(data_pred, data_true):
#         assert item_pred['sample_id'] == item_true['sample_id'], f"sample_id 不一致: {item_pred['sample_id']} != {item_true['sample_id']}"
#
#         if item_true['task_type'] != 'hate-detection':
#             continue
#
#         true_label, true_expl = item_true['target'].split(' <SEP> ')
#         pred_label, pred_expl = item_pred['target'].split(' <SEP> ')
#
#         y_true.append(true_label.strip())
#         y_pred.append(pred_label.strip())
#         explanation_true.append(true_expl.strip())
#         explanation_pred.append(pred_expl.strip())
#
#     # === 分类指标 ===
#     acc = round(100 * accuracy_score(y_true, y_pred), 4)
#     macro_f1 = round(100 * f1_score(y_true, y_pred, average='macro'), 4)
#
#     # === 文本生成指标 ===
#     N = len(explanation_true)
#     sum_bleu = 0
#     sum_rouge = 0
#     sum_meteor = 0
#     sum_bertscore = 0
#
#     new_true = []
#     new_pred = []
#
#     for i in tqdm(range(N), desc="计算生成指标"):
#         gt = explanation_true[i]
#         pred = explanation_pred[i]
#
#         if gt == "none" and pred == "none":
#             sum_bleu += 1
#             sum_rouge += 1
#             sum_meteor += 1
#             sum_bertscore += 1
#         elif gt != "none" and pred != "none":
#             new_true.append(gt)
#             new_pred.append(pred)
#
#             # BLEU-4
#             sum_bleu += nltk.translate.bleu_score.corpus_bleu(
#                 [word_tokenize(gt)],
#                 [word_tokenize(pred)],
#                 weights=(0.25, 0.25, 0.25, 0.25),
#                 smoothing_function=cc.method4
#             )
#
#             # Rouge
#             rouge = rouge_scr.score(gt, pred)
#             sum_rouge += rouge["rougeL"].fmeasure
#
#             # METEOR
#             try:
#                 meteor_score = round(meteor([word_tokenize(gt)], word_tokenize(pred)), 1)
#                 sum_meteor += meteor_score
#             except:
#                 sum_meteor += 0.25
#
#     # BERTScore（F1）
#     with torch.no_grad():
#         if new_pred:
#             _, _, F1 = bert_score.score(new_pred, new_true, lang='en')
#             sum_bertscore += F1.sum().item()
#         else:
#             sum_bertscore = N  # 全是 none 时直接给满分
#
#     # 汇总结果
#     results = {
#         'Accuracy': acc,
#         'Macro F1': macro_f1,
#         'BLEU-4': round(100 * sum_bleu / N, 4),
#         'ROUGE-L': round(100 * sum_rouge / N, 4),
#         'METEOR': round(100 * sum_meteor / N, 4),
#         'BERTScore': round(100 * sum_bertscore / N, 4)
#     }
#
#     return results
def evaluate_hate_detection_from_files(pred_file, truth_file):
    import json
    from sklearn.metrics import f1_score, precision_score, recall_score

    # 存储真实标签和预测标签（转为整数格式，避免字符串对比问题）
    y_true = []
    y_pred = []

    # 1. 读取并预处理数据（过滤空行，确保数据完整性）
    with open(pred_file, 'r', encoding='utf-8') as f_pred, open(truth_file, 'r', encoding='utf-8') as f_true:
        # 读取所有非空行（避免空行导致的JSON解析错误）
        pred_lines = [line.strip() for line in f_pred if line.strip()]
        true_lines = [line.strip() for line in f_true if line.strip()]

        # 校验预测文件与真实文件的行数一致性
        assert len(pred_lines) == len(true_lines), \
            f"预测文件和真实文件行数不一致: 预测{len(pred_lines)}行 vs 真实{len(true_lines)}行"

        # 2. 逐样本提取仇恨检测任务（hate-detection）的标签
        for pred_line, true_line in zip(pred_lines, true_lines):
            # 解析JSON格式数据
            pred_item = json.loads(pred_line)
            true_item = json.loads(true_line)

            # 仅处理仇恨检测任务数据（过滤其他任务）
            if true_item.get('task_type') != 'hate-detection' or pred_item.get('task_type') != 'hate-detection':
                continue

            # 校验样本ID一致性（确保预测与真实标签对应）
            pred_sample_id = pred_item.get('sample_id', '')
            true_sample_id = true_item.get('sample_id', '')
            assert pred_sample_id == true_sample_id, \
                f"sample_id 不一致: 预测ID={pred_sample_id} != 真实ID={true_sample_id}"

            # 兼容数字标签和当前数据的 normal/hate <SEP> 说明格式。
            true_label = parse_hate_label(true_item.get('target'), true_sample_id, "真值")
            pred_label = parse_hate_label(pred_item.get('target'), pred_sample_id, "预测")

            # 校验标签合法性（确保仅为0或1，避免非法值影响评估）
            assert true_label in (0, 1), f"非法真实标签: {true_label}（仅支持0=非仇恨，1=仇恨）"
            assert pred_label in (0, 1), f"非法预测标签: {pred_label}（仅支持0=非仇恨，1=仇恨）"

            # 收集有效标签
            y_true.append(true_label)
            y_pred.append(pred_label)

    # 3. 校验有效样本数量（避免无仇恨检测任务数据导致的计算错误）
    assert len(y_true) > 0 and len(y_pred) > 0, \
        "无有效仇恨检测任务样本（请检查数据中是否包含task_type='hate-detection'的样本）"

    # 4. 计算二分类核心评估指标
    # 仇恨类（标签1）的精确率、召回率、F1（重点关注，因仇恨检测常需优先识别正类）
    precision_hate = precision_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    recall_hate = recall_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    f1_hate = f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)

    # 非仇恨类（标签0）的精确率、召回率、F1（辅助分析模型在负类上的表现）
    precision_non_hate = precision_score(y_true, y_pred, average="binary", pos_label=0, zero_division=0)
    recall_non_hate = recall_score(y_true, y_pred, average="binary", pos_label=0, zero_division=0)
    f1_non_hate = f1_score(y_true, y_pred, average="binary", pos_label=0, zero_division=0)

    # Macro-F1（对两类F1取平均，综合评估模型性能）
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # 5. 组织评估结果（清晰区分各类指标，便于结果解读）
    return {
        "任务信息": {
            "任务类型": "hate-detection（仇恨检测）",
            "分类类型": "二分类（0=非仇恨，1=仇恨）",
            "有效评估样本数": len(y_true)
        },
        "仇恨类（标签1）指标": {
            "Precision（精确率）": round(precision_hate, 4),
            "Recall（召回率）": round(recall_hate, 4),
            "F1-Score": round(f1_hate, 4)
        },
        "非仇恨类（标签0）指标": {
            "Precision（精确率）": round(precision_non_hate, 4),
            "Recall（召回率）": round(recall_non_hate, 4),
            "F1-Score": round(f1_non_hate, 4)
        },
        "综合评估指标": {
            "Macro-F1": round(macro_f1, 4)
        }
    }

# irony-detection任务
def evaluate_irony_from_files(pred_file, truth_file):
    import json
    from sklearn.metrics import f1_score, precision_score, recall_score
    y_true = []
    y_pred = []

    with open(pred_file, 'r', encoding='utf-8') as f_pred, open(truth_file, 'r', encoding='utf-8') as f_true:
        # 先读取所有行并检查数量是否一致
        pred_lines = [line.strip() for line in f_pred if line.strip()]
        true_lines = [line.strip() for line in f_true if line.strip()]

        assert len(pred_lines) == len(true_lines), \
            f"预测文件和真实文件行数不一致: {len(pred_lines)} vs {len(true_lines)}"

        for pred_line, true_line in zip(pred_lines, true_lines):
            pred_item = json.loads(pred_line)
            true_item = json.loads(true_line)

            if true_item['task_type'] == 'irony-detection':
                assert true_item['sample_id'] == pred_item['sample_id'], \
                    f"sample_id 不一致: {pred_item['sample_id']} != {true_item['sample_id']}"

                # 转换为整数并添加到列表
                y_true.append(int(true_item['target']))
                y_pred.append(int(pred_item['target']))

    # 计算针对sarcastic类(标签1)的精确率、召回率和F1
    precision_sarcastic = precision_score(y_true, y_pred, average="binary", pos_label=1)
    recall_sarcastic = recall_score(y_true, y_pred, average="binary", pos_label=1)
    f1_sarcastic = f1_score(y_true, y_pred, average="binary", pos_label=1)

    # 计算Macro-F1 (对所有类别取平均)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    return {
        'Precision (Sarcastic)': precision_sarcastic,
        'Recall (Sarcastic)': recall_sarcastic,
        'F1 Sarcastic': f1_sarcastic,
        'Macro F1': macro_f1
    }


# # NER任务
# def parse_entities(target_str):
#     """解析target字符串为实体集合"""
#     if not target_str.strip():
#         return set()
#     entities = set()
#     for item in target_str.strip().split('<SEP>'):
#         if ':' in item:
#             entity, etype = item.split(':', 1)
#             entities.add((entity.strip(), etype.strip()))
#     return entities
#
#
# def evaluate_ner(pred_file, true_file):
#     import json
#     from collections import defaultdict
#
#     # 初始化统计字典
#     true_positives = defaultdict(int)
#     false_positives = defaultdict(int)
#     false_negatives = defaultdict(int)
#
#     # 读取文件
#     with open(pred_file, encoding='utf-8') as f_pred, open(true_file, encoding='utf-8') as f_true:
#         for line_pred, line_true in zip(f_pred, f_true):
#             pred_data = json.loads(line_pred)
#             true_data = json.loads(line_true)
#
#             if pred_data['task_type'] != 'NER' or true_data['task_type'] != 'NER':
#                 continue
#
#             # 解析实体
#             pred_entities = parse_entities(pred_data['target'])
#             true_entities = parse_entities(true_data['target'])
#             # print(pred_entities, true_entities)
#             # print(len(pred_entities),len(true_entities))
#
#             # 统计每个类型的TP/FP/FN
#             for e in pred_entities:
#                 if e in true_entities:
#                     true_positives[e[1]] += 1
#                 else:
#                     false_positives[e[1]] += 1
#
#             for e in true_entities:
#                 if e not in pred_entities:
#                     false_negatives[e[1]] += 1
#
#     # 计算Micro F1
#     total_tp = sum(true_positives.values())
#     total_fp = sum(false_positives.values())
#     total_fn = sum(false_negatives.values())
#
#     micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
#     micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
#     micro_f1 = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall) if (
#             micro_precision + micro_recall) > 0 else 0
#
#     # 计算Macro F1
#     all_types = set(true_positives) | set(false_positives) | set(false_negatives)
#     macro_f1 = 0
#     valid_types = 0
#
#     for t in all_types:
#         tp = true_positives.get(t, 0)
#         fp = false_positives.get(t, 0)
#         fn = false_negatives.get(t, 0)
#
#         precision = tp / (tp + fp) if (tp + fp) > 0 else 0
#         recall = tp / (tp + fn) if (tp + fn) > 0 else 0
#         if (precision + recall) > 0:
#             macro_f1 += 2 * (precision * recall) / (precision + recall)
#             valid_types += 1
#
#     macro_f1 = macro_f1 / valid_types if valid_types > 0 else 0
#
#     return {
#         'Micro F1': micro_f1,
#         'Macro F1': macro_f1
#     }


def parse_entities(target_str):
    """解析target字符串为实体集合"""
    if target_str is None or not target_str.strip():
        return set()
    entities = set()
    for item in target_str.strip().split('<SEP>'):
        if ':' in item:
            entity, etype = item.split(':', 1)
            entities.add((entity.strip(), etype.strip()))
    return entities


def evaluate_ner(pred_file, true_file):
    import json
    from collections import defaultdict

    # 初始化统计字典
    true_positives = defaultdict(int)
    false_positives = defaultdict(int)
    false_negatives = defaultdict(int)

    # 读取文件
    with open(pred_file, encoding='utf-8') as f_pred, open(true_file, encoding='utf-8') as f_true:
        for line_num, (line_pred, line_true) in enumerate(zip(f_pred, f_true), 1):
            try:
                pred_data = json.loads(line_pred)
                true_data = json.loads(line_true)

                if pred_data.get('task_type') != 'NER' or true_data.get('task_type') != 'NER':
                    continue

                # 解析实体
                pred_entities = parse_entities(pred_data.get('target'))
                true_entities = parse_entities(true_data.get('target'))

                # 统计每个类型的TP/FP/FN
                for e in pred_entities:
                    if e in true_entities:
                        true_positives[e[1]] += 1
                    else:
                        false_positives[e[1]] += 1

                for e in true_entities:
                    if e not in pred_entities:
                        false_negatives[e[1]] += 1

            except json.JSONDecodeError as e:
                print(f"JSON解析错误 (行 {line_num}):")
                print(f"预测数据: {line_pred.strip()}")
                print(f"真实数据: {line_true.strip()}")
                print(f"错误信息: {str(e)}\n")
                continue
            except KeyError as e:
                print(f"缺少必要字段 (行 {line_num}):")
                print(f"预测数据: {line_pred.strip()}")
                print(f"真实数据: {line_true.strip()}")
                print(f"错误信息: 缺少字段 {str(e)}\n")
                continue
            except AttributeError as e:
                print(f"属性错误 (行 {line_num}):")
                print(f"预测数据: {line_pred.strip()}")
                print(f"真实数据: {line_true.strip()}")
                print(f"错误信息: {str(e)}\n")
                continue
            except Exception as e:
                print(f"未知错误 (行 {line_num}):")
                print(f"预测数据: {line_pred.strip()}")
                print(f"真实数据: {line_true.strip()}")
                print(f"错误信息: {str(e)}\n")
                continue

    # 计算Micro F1
    total_tp = sum(true_positives.values())
    total_fp = sum(false_positives.values())
    total_fn = sum(false_negatives.values())

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    micro_f1 = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall) if (
            micro_precision + micro_recall) > 0 else 0

    # 计算Macro F1
    all_types = set(true_positives) | set(false_positives) | set(false_negatives)
    macro_f1 = 0
    valid_types = 0

    for t in all_types:
        tp = true_positives.get(t, 0)
        fp = false_positives.get(t, 0)
        fn = false_negatives.get(t, 0)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        if (precision + recall) > 0:
            macro_f1 += 2 * (precision * recall) / (precision + recall)
            valid_types += 1

    macro_f1 = macro_f1 / valid_types if valid_types > 0 else 0

    return {
        'Micro F1': micro_f1,
        'Macro F1': macro_f1
    }

#stance_detection
# stance_detection
def evaluate_stance_detection_from_files(predictions_file, targets_file):
    import json
    from sklearn.metrics import precision_score, recall_score
    import numpy as np

    def load_json(file_path):
        with open(file_path, 'r', encoding='utf-8') as file:
            return [json.loads(line) for line in file]

    predictions_data = load_json(predictions_file)
    targets_data = load_json(targets_file)

    stance_results = {}

    for pred_item, target_item in zip(predictions_data, targets_data):
        if pred_item['task_type'] == 'stance-detection' and target_item['task_type'] == 'stance-detection':
            assert pred_item['sample_id'] == target_item['sample_id'], \
                f"sample_id 不一致: {pred_item['sample_id']} != {target_item['sample_id']}"
            sample_id = pred_item['sample_id']
            politician = sample_id.split('_')[0]

            pred_label = pred_item['target']
            true_label = target_item['target']

            # 判断是否为合法标签
            if pred_label not in ["0", "1"] or true_label not in ["0", "1"]:
                print(f"[警告] 非法标签跳过：sample_id={sample_id}, y_true={true_label}, y_pred={pred_label}")
                continue

            if politician not in stance_results:
                stance_results[politician] = {'y_true': [], 'y_pred': []}

            stance_results[politician]['y_true'].append(true_label)
            stance_results[politician]['y_pred'].append(pred_label)

    final_results = {}
    favg_list = []

    for politician, values in stance_results.items():
        y_true = values['y_true']
        y_pred = values['y_pred']

        if not y_true or not y_pred:
            print(f"[警告] 政治人物 {politician} 没有有效数据，跳过。")
            continue

        labels = ["0", "1"]  # 只考虑 Favor 和 Against

        try:
            p_favor = precision_score(y_true, y_pred, pos_label="0", labels=labels, average='binary', zero_division=0)
            r_favor = recall_score(y_true, y_pred, pos_label="0", labels=labels, average='binary', zero_division=0)
            f_favor = 2 * p_favor * r_favor / (p_favor + r_favor) if (p_favor + r_favor) > 0 else 0

            p_against = precision_score(y_true, y_pred, pos_label="1", labels=labels, average='binary', zero_division=0)
            r_against = recall_score(y_true, y_pred, pos_label="1", labels=labels, average='binary', zero_division=0)
            f_against = 2 * p_against * r_against / (p_against + r_against) if (p_against + r_against) > 0 else 0

            favg = (f_favor + f_against) / 2
            favg_list.append(favg)

            final_results[politician] = round(favg, 4)  # 保留四位小数
        except ValueError as e:
            print(f"[错误] 计算 {politician} 的评分时出错：{e}")
            continue

    final_results['Fmacro'] = round(np.mean(favg_list), 4) if favg_list else 0.0

    return final_results



def evaluate_topic_classification_from_files(pred_file, true_file):
    import json
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    from sklearn.preprocessing import MultiLabelBinarizer

    # 显式标签映射表
    LABEL2ID = {
        "arts_&_culture": 0,
        "business_&_entrepreneurs": 1,
        "celebrity_&_pop_culture": 2,
        "diaries_&_daily_life": 3,
        "family": 4,
        "fashion_&_style": 5,
        "film_tv_&_video": 6,
        "fitness_&_health": 7,
        "food_&_dining": 8,
        "gaming": 9,
        "learning_&_educational": 10,
        "music": 11,
        "news_&_social_concern": 12,
        "other_hobbies": 13,
        "relationships": 14,
        "science_&_technology": 15,
        "sports": 16,
        "travel_&_adventure": 17,
        "youth_&_student_life": 18
    }

    y_true = []
    y_pred = []
    error_samples = []  # 用于收集错误的样本信息

    with open(true_file, 'r', encoding='utf-8') as f_true, open(pred_file, 'r', encoding='utf-8') as f_pred:
        for true_line, pred_line in zip(f_true, f_pred):
            true_item = json.loads(true_line.strip())
            pred_item = json.loads(pred_line.strip())

            if true_item.get('task_type') == 'topic_classification':
                if true_item['sample_id'] != pred_item['sample_id']:
                    raise AssertionError(
                        f"sample_id 不一致: {pred_item['sample_id']} != {true_item['sample_id']}"
                    )

                # true_labels = true_item['target'].split('<SEP>')
                # pred_labels = pred_item['target'].split('<SEP>')
                true_labels = [label.strip() for label in true_item['target'].split('<SEP>')]  # 分割并去除空格
                pred_labels = [label.strip() for label in pred_item['target'].split('<SEP>')]

                # 检查标签是否全部在 LABEL2ID 中
                missing_true = [label for label in true_labels if label not in LABEL2ID]
                missing_pred = [label for label in pred_labels if label not in LABEL2ID]

                if missing_true or missing_pred:
                    error_samples.append({
                        'sample_id': true_item['sample_id'],
                        'missing_in_true': missing_true,
                        'missing_in_pred': missing_pred
                    })
                    # 忽略该样本，继续下一个
                    continue

                true_ids = [LABEL2ID[label] for label in true_labels]
                pred_ids = [LABEL2ID[label] for label in pred_labels]

                y_true.append(true_ids)
                y_pred.append(pred_ids)

    # 如果没有有效样本，则不计算指标
    if not y_true or not y_pred:
        result = {
            'Category F1 Scores': {},
            'Macro Precision': None,
            'Macro Recall': None,
            'Macro F1': None,
            'Micro F1': None,
            'Accuracy': None,
            'error_samples': error_samples
        }
        return result

    # 固定标签顺序为 0 ~ 18
    all_class_ids = list(range(len(LABEL2ID)))
    mlb = MultiLabelBinarizer(classes=all_class_ids)

    y_true_bin = mlb.fit_transform(y_true)
    y_pred_bin = mlb.transform(y_pred)

    # 计算各项指标
    category_f1 = f1_score(y_true_bin, y_pred_bin, average=None)
    macro_precision = precision_score(y_true_bin, y_pred_bin, average='macro', zero_division=0)
    macro_recall = recall_score(y_true_bin, y_pred_bin, average='macro', zero_division=0)
    macro_f1 = f1_score(y_true_bin, y_pred_bin, average='macro', zero_division=0)
    micro_f1 = f1_score(y_true_bin, y_pred_bin, average='micro', zero_division=0)
    accuracy = accuracy_score(y_true_bin, y_pred_bin)

    result = {
        'Category F1 Scores': {list(LABEL2ID.keys())[i]: category_f1[i] for i in range(len(LABEL2ID))},
        'Macro Precision': macro_precision,
        'Macro Recall': macro_recall,
        'Macro F1': macro_f1,
        'Micro F1': micro_f1,
        'Accuracy': accuracy,
        'error_samples': error_samples  # 错误数据也一并返回
    }

    return result


def evaluate_metaphor_sentiment_from_files(predictions_file, targets_file):
    import json
    from sklearn.metrics import precision_score, recall_score, f1_score
    import numpy as np

    def load_json(file_path):
        """加载按行JSON文件，过滤空行"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return [json.loads(line.strip()) for line in f if line.strip()]
        except Exception as e:
            raise ValueError(f"文件{file_path}加载失败：{str(e)}（检查路径/JSON格式）")

    # 1. 加载数据并校验总量
    pred_data = load_json(predictions_file)
    true_data = load_json(targets_file)
    if len(pred_data) != len(true_data):
        raise ValueError(f"数据量不匹配：预测{len(pred_data)}条 vs 真实{len(true_data)}条")

    # 2. 收集隐喻情感任务（metaphor_detection）的有效标签
    all_y_true, all_y_pred = [], []
    LEGAL_LABELS = ["1", "2", "3", "4", "5", "6", "7"]  # 合法标签（字符串格式）

    for idx, (pred_item, true_item) in enumerate(zip(pred_data, true_data)):
        # 只处理目标任务，跳过其他任务
        if pred_item.get("task_type") != "metaphor_detection" or true_item.get("task_type") != "metaphor_detection":
            continue

        # 样本ID不一致时报错，强制数据对齐
        pred_id = pred_item.get("sample_id", "未知ID")
        true_id = true_item.get("sample_id", "未知ID")
        if pred_id != true_id:
            raise ValueError(f"样本ID不一致（索引{idx}）：预测ID={pred_id} vs 真实ID={true_id}（请确保数据按样本ID对齐）")

        # 提取并校验标签合法性
        pred_label = str(pred_item.get("target", "")).strip()
        true_label = str(true_item.get("target", "")).strip()
        if pred_label in LEGAL_LABELS and true_label in LEGAL_LABELS:
            all_y_true.append(true_label)
            all_y_pred.append(pred_label)

    # 3. 校验有效样本是否存在
    if not all_y_true:
        raise ValueError("无有效评估样本（仅保留task_type=metaphor_detection且标签合法的样本）")

    # 4. 计算Macro-F1核心指标（修复average参数：将'none'改为None）
    try:
        # 每类指标：average=None 表示返回每个类别的单独指标
        per_class_p = precision_score(
            all_y_true, all_y_pred, labels=LEGAL_LABELS, average=None, zero_division=0
        )
        per_class_r = recall_score(
            all_y_true, all_y_pred, labels=LEGAL_LABELS, average=None, zero_division=0
        )
        per_class_f1 = f1_score(
            all_y_true, all_y_pred, labels=LEGAL_LABELS, average=None, zero_division=0
        )
        # Macro平均：对所有类别的指标取算术平均
        macro_p = np.mean(per_class_p)
        macro_r = np.mean(per_class_r)
        macro_f1 = np.mean(per_class_f1)

        # 5. 组织精简结果
        label_meaning = {"1": "乐", "2": "好", "3": "怒", "4": "哀", "5": "惧", "6": "恶", "7": "惊"}
        return {
            "任务": "中文隐喻情感分析（metaphor_detection）",
            "有效样本数": len(all_y_true),
            "每类F1": {f"标签{l}（{label_meaning[l]}）": round(f1, 4) for l, f1 in zip(LEGAL_LABELS, per_class_f1)},
            "核心指标": {
                "Macro-Precision": round(macro_p, 4),
                "Macro-Recall": round(macro_r, 4),
                "Macro-F1": round(macro_f1, 4)
            }
        }
    except Exception as e:
        raise RuntimeError(f"指标计算错误：{str(e)}")

def evaluate_ai_text_detection_from_files(predictions_file, targets_file):
    import json
    from sklearn.metrics import precision_score, recall_score
    import numpy as np

    def load_json(file_path):
        """加载JSON格式的预测结果和目标标签文件"""
        with open(file_path, 'r', encoding='utf-8') as file:
            return [json.loads(line) for line in file]

    # 加载预测结果和目标标签数据
    predictions_data = load_json(predictions_file)
    targets_data = load_json(targets_file)

    # 存储评估结果的字典
    ai_detection_results = {}

    # 遍历预测和目标数据
    for pred_item, target_item in zip(predictions_data, targets_data):
        # 只处理AI文本检测任务
        if pred_item['task_type'] == 'ai_text-detection' and target_item['task_type'] == 'ai_text-detection':
            # 确保样本ID一致
            assert pred_item['sample_id'] == target_item['sample_id'], \
                f"sample_id 不一致: {pred_item['sample_id']} != {target_item['sample_id']}"

            sample_id = pred_item['sample_id']
            # 这里可以根据需要提取更多维度的分组信息，如文本类型等
            # 示例：假设sample_id格式为"type_xxx"，提取类型作为分组键
            # text_type = sample_id.split('_')[0]
            # 简单处理：使用统一的键存储所有数据
            group_key = "all_samples"

            # 获取预测标签和真实标签
            pred_label = pred_item['target']
            true_label = target_item['target']

            # 检查标签合法性（必须是0或1）
            if pred_label not in ["0", "1"] or true_label not in ["0", "1"]:
                print(f"[警告] 非法标签跳过：sample_id={sample_id}, y_true={true_label}, y_pred={pred_label}")
                continue

            # 初始化分组数据结构
            if group_key not in ai_detection_results:
                ai_detection_results[group_key] = {'y_true': [], 'y_pred': []}

            # 存储标签
            ai_detection_results[group_key]['y_true'].append(true_label)
            ai_detection_results[group_key]['y_pred'].append(pred_label)

    final_results = {}
    favg_list = []

    # 计算每个分组的评估指标
    for group, values in ai_detection_results.items():
        y_true = values['y_true']
        y_pred = values['y_pred']

        # 跳过没有有效数据的分组
        if not y_true or not y_pred:
            print(f"[警告] 分组 {group} 没有有效数据，跳过。")
            continue

        # 定义标签集合（二分类：0和1）
        labels = ["0", "1"]

        try:
            # 计算标签0的精确率、召回率和F1分数
            p0 = precision_score(y_true, y_pred, pos_label="0", labels=labels, average='binary', zero_division=0)
            r0 = recall_score(y_true, y_pred, pos_label="0", labels=labels, average='binary', zero_division=0)
            f0 = 2 * p0 * r0 / (p0 + r0) if (p0 + r0) > 0 else 0

            # 计算标签1的精确率、召回率和F1分数
            p1 = precision_score(y_true, y_pred, pos_label="1", labels=labels, average='binary', zero_division=0)
            r1 = recall_score(y_true, y_pred, pos_label="1", labels=labels, average='binary', zero_division=0)
            f1 = 2 * p1 * r1 / (p1 + r1) if (p1 + r1) > 0 else 0

            # 计算两个类别的F1平均值
            favg = (f0 + f1) / 2
            favg_list.append(favg)

            # 存储结果，保留四位小数
            final_results[group] = round(favg, 4)
        except ValueError as e:
            print(f"[错误] 计算分组 {group} 的评分时出错：{e}")
            continue

    # 计算所有分组的宏平均F1分数
    final_results['Fmacro'] = round(np.mean(favg_list), 4) if favg_list else 0.0

    return final_results

def parse_hate_label(value, sample_id, role):
    labels = {"0": 0, "1": 1, "normal": 0, "hate": 1}
    label = str(value).split("<SEP>", 1)[0].strip().casefold()
    if label not in labels:
        raise ValueError(f"{role}仇恨标签格式无效，样本 {sample_id}")
    return labels[label]


TASK_EVALUATORS = {
    "hate-detection": evaluate_hate_detection_from_files,
    "stance-detection": evaluate_stance_detection_from_files,
    "NER": evaluate_ner,
    "topic_classification": evaluate_topic_classification_from_files,
}


def prediction_keys(path):
    with path.open(encoding="utf-8-sig") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    return [(record["task_type"], record["sample_id"]) for record in records]


def main():
    project = Path(__file__).resolve().parents[1]
    pilot = project.parent / "repro_smoke" / "paper_tasks_pilot_20261207_100927"
    parser = argparse.ArgumentParser(description="评估预测 JSONL 与逐条对齐的真值 JSONL。")
    parser.add_argument("--pred-file", type=Path, default=pilot / "prediction" / "test_predictions.json")
    parser.add_argument("--truth-file", type=Path, default=pilot / "pilot_test.json")
    parser.add_argument("--tasks", nargs="+", choices=TASK_EVALUATORS, default=list(TASK_EVALUATORS))
    parser.add_argument("--output-file", type=Path)
    args = parser.parse_args()

    try:
        predicted = prediction_keys(args.pred_file)
        labelled = prediction_keys(args.truth_file)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if not labelled or predicted != labelled or len(labelled) != len(set(labelled)):
        parser.error("预测和真值必须非空，并且 task_type 和 sample_id 顺序完全一致且无重复。")

    report = {"pred_file": str(args.pred_file), "truth_file": str(args.truth_file), "samples": len(labelled), "tasks": {}}
    counts = Counter(task for task, _ in labelled)
    failures = 0
    for task in args.tasks:
        result = {"samples": counts[task]}
        if not counts[task]:
            result["status"] = "no_samples"
        else:
            try:
                result["metrics"] = TASK_EVALUATORS[task](args.pred_file, args.truth_file)
                result["status"] = "evaluated"
            except (ValueError, AssertionError) as error:
                result.update(status="invalid_input", error=str(error))
                failures += 1
        report["tasks"][task] = result

    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output_file:
        args.output_file.write_text(rendered + chr(10), encoding="utf-8")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
