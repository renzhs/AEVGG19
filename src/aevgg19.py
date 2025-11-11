import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf

# 配置GPU显存动态分配（保留原逻辑，新增日志）
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_visible_devices(gpus[0], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"GPU可用: {gpus[0].name}，已启用动态显存分配")
    except RuntimeError as e:
        print(f"GPU配置错误: {str(e)}")
else:
    print("未检测到GPU，将使用CPU训练")

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from tensorflow.keras.applications.vgg19 import VGG19, preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import pandas as pd

from imagematting import matting_foreground_single_img

# 设置随机种子，确保结果可复现
tf.random.set_seed(42)
np.random.seed(42)

# 数据路径配置
data_dir = "data/train"  # 使用单个数据目录
test_dir = "data/validation"
batch_size = 32
image_size = (224, 224)
foreground_threshold = 128
num_classes = len(os.listdir(data_dir))  # 获取类别数量


# 自定义数据生成器，同时加载图像和显著性图
class DataGenerator(keras.utils.Sequence):
    def __init__(self, data_dir, image_size, batch_size, shuffle=True, augment=False):
        self.data_dir = data_dir
        self.image_size = image_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.classes = sorted(os.listdir(data_dir))
        self.class_indices = {cls: i for i, cls in enumerate(self.classes)}
        self.samples = []

        # 收集所有图像和对应的显著性图路径
        for cls in self.classes:
            cls_dir = os.path.join(data_dir, cls)
            for img_name in os.listdir(cls_dir):
                if img_name.endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(cls_dir, img_name)
                    self.samples.append((img_path, self.class_indices[cls]))

        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.samples) / self.batch_size))

    def __getitem__(self, idx):
        batch_samples = self.samples[idx * self.batch_size:(idx + 1) * self.batch_size]
        X_images = []
        X_masks = []
        y = []

        for img_path, label in batch_samples:
            # 加载并预处理图像（保持不变）
            img = Image.open(img_path).convert('RGB')
            img = img.resize(self.image_size)
            img = np.array(img)
            img = preprocess_input(img)  # VGG19预处理，形状：(224,224,3)

            # 加载并预处理显著性图（核心修改部分）
            # 1. 读取原始图像并抠图
            original_img = cv2.imread(img_path)  # cv2默认返回BGR格式（3通道）
            mask = matting_foreground_single_img(original_img)  # 假设返回的是3通道或单通道

            # 2. 确保mask是单通道（灰度图）
            if len(mask.shape) == 3:  # 如果是3通道（BGR），转为单通道灰度图
                mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)  # 转为单通道

            # 3. 调整尺寸并归一化
            mask = cv2.resize(mask, self.image_size)  # 形状：(224,224)
            mask = z_score_normalize(mask)
            mask = np.array(mask, dtype=np.float32)  # 转为float32（与模型输入类型一致）
            mask = mask / 255.0  # 归一化到[0,1]

            # 4. 添加通道维度（确保最终形状为(224,224,1)）
            mask = np.expand_dims(mask, axis=-1)  # 形状：(224,224,1)

            # 数据增强（保持不变）
            if self.augment:
                if np.random.random() > 0.5:
                    img = np.fliplr(img)
                    mask = np.fliplr(mask)

            X_images.append(img)
            X_masks.append(mask)
            y.append(label)

        # 返回元组格式（已修正）
        return (np.array(X_images), np.array(X_masks)), np.array(y)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.samples)


def z_score_normalize(saliency_map, target_mean=125, target_std=30):
    # Convert to float32 if needed
    saliency_map = saliency_map.astype(np.float32)

    # 计算前景区域比例
    foreground_mask = saliency_map > foreground_threshold
    foreground_ratio = np.sum(foreground_mask) / saliency_map.size

    # 根据前景区域比例动态调整目标均值和标准差
    if foreground_ratio > 0.5:
        # 前景区域较大：增强前景，抑制背景
        adjusted_target_mean = target_mean + 30  # 提高均值，使整体更亮
        adjusted_target_std = target_std - 10  # 减小标准差，使分布更集中
    elif foreground_ratio < 0.2:
        # 前景区域较小：增强背景，突出前景
        adjusted_target_mean = target_mean - 30  # 降低均值，使整体更暗
        adjusted_target_std = target_std + 15  # 增大标准差，增强对比度
    else:
        # 前景区域适中：保持原参数
        adjusted_target_mean = target_mean
        adjusted_target_std = target_std

    # 计算原始均值和标准差
    mean = np.mean(saliency_map)
    std = np.std(saliency_map)

    # Avoid division by zero
    if std < 1e-8:
        std = 1.0

    # 应用Z-Score归一化
    normalized = (saliency_map - mean) / std * adjusted_target_std + adjusted_target_mean

    # Clip values to [0, 255] range
    normalized = np.clip(normalized, 0, 255)

    return normalized.astype(np.uint8)


# 创建数据集生成器实例，准备划分
data_generator = DataGenerator(
    data_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=True,
    augment=True
)

# 获取所有样本路径和标签
all_samples = data_generator.samples

# 划分训练集和验证集(8:2)
train_samples, val_samples = train_test_split(
    all_samples,
    test_size=0.2,
    random_state=42,
    stratify=[s[1] for s in all_samples]  # 保持类别分布一致
)

# 打印数据集大小信息
print("\n数据集划分信息:")
print(f"总样本数: {len(all_samples)}")
print(f"训练集样本数: {len(train_samples)} ({(len(train_samples) / len(all_samples)) * 100:.1f}%)")
print(f"验证集样本数: {len(val_samples)} ({(len(val_samples) / len(all_samples)) * 100:.1f}%)")

# 创建训练集生成器
train_generator = DataGenerator(
    data_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=True,
    augment=True
)
train_generator.samples = train_samples  # 使用划分后的训练样本

# 创建验证集生成器
val_generator = DataGenerator(
    data_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False,  # 验证集不需要shuffle
    augment=False  # 验证集不需要数据增强
)
val_generator.samples = val_samples  # 使用划分后的验证样本

# 创建测试集生成器
test_generator = DataGenerator(
    test_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False,  # 测试集不需要shuffle
    augment=False  # 测试集不需要数据增强
)

# 打印测试集样本数
print(f"测试集样本数: {len(test_generator.samples)}")


# 主分支输入：原始图像
# 辅助分支输入：显著性图
def build_double_branch_model(input_shape, num_classes, dropout_rate=0.5):
    # 主分支：VGG19
    base_model = VGG19(weights='imagenet', include_top=False, input_shape=input_shape)
    for layer in base_model.layers[:-4]:
        layer.trainable = False
    img_input = base_model.input
    img_features = base_model.output  # (7,7,512)

    # 辅助分支：显著性图
    mask_input = layers.Input(shape=(input_shape[0], input_shape[1], 1))
    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(mask_input)
    x = layers.MaxPooling2D((2, 2))(x)  # 112x112
    x = layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 56x56
    x = layers.Conv2D(256, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 28x28
    x = layers.Conv2D(512, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 14x14
    x = layers.Conv2D(512, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)  # 7x7
    mask_features = layers.Conv2D(512, (1, 1), padding='same', activation='sigmoid')(x)  # (7,7,512)

    # ==================== 增强层 ====================
    # 方法1：直接在最终特征上增强（推荐，最简单）
    enhanced_img_features = layers.Multiply(name='feature_enhancement')([img_features, mask_features])

    # ==================== 增强层结束 ====================

    # ==================== 双分支独立处理 ====================
    # 分支1: 处理增强后的图像特征
    branch1 = layers.GlobalAveragePooling2D(name='branch1_gap')(enhanced_img_features)  # (512,)
    branch1 = layers.Dense(128, activation='relu', name='branch1_fc')(branch1)
    branch1 = layers.Dropout(dropout_rate)(branch1)

    # 分支2: 处理显著性特征
    branch2 = layers.GlobalAveragePooling2D(name='branch2_gap')(mask_features)  # (512,)
    branch2 = layers.Dense(128, activation='relu', name='branch2_fc')(branch2)
    branch2 = layers.Dropout(dropout_rate)(branch2)

    # ==================== 双分支融合 ====================
    # 方法1: 拼接融合
    fusion = layers.Concatenate(name='branch_fusion')([branch1, branch2])  # (256,)

    # 方法2: 加权相加（可选）
    # fusion = layers.Add(name='branch_add')([branch1, branch2])  # (128,)

    # ==================== 最终分类层 ====================
    fusion = layers.Dense(256, activation='relu', name='final_fusion')(fusion)
    fusion = layers.Dropout(dropout_rate)(fusion)
    outputs = layers.Dense(num_classes, activation='softmax', name='classification')(fusion)

    model = Model(inputs=[img_input, mask_input], outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# 创建模型
model = build_double_branch_model(input_shape=(224, 224, 3), num_classes=num_classes)
model.summary()

# 设置回调函数
callbacks = [
    ModelCheckpoint(
        "vgg19_with_saliency_double_flowers.h5",
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        verbose=1
    )
]

# 训练模型
history = model.fit(
    train_generator,
    epochs=50,
    validation_data=val_generator,
    callbacks=callbacks
)


# 在验证集上进行预测
def evaluate_model(model, generator):
    # 获取所有预测结果和真实标签
    y_true = []
    y_pred_probs = []

    for i in range(len(generator)):
        (X_img, X_mask), y = generator[i]
        y_true.extend(y)
        y_pred = model.predict([X_img, X_mask], verbose=0)
        y_pred_probs.extend(y_pred)

    y_true = np.array(y_true)
    y_pred_probs = np.array(y_pred_probs)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # 计算评估指标
    print("\n" + "=" * 50)
    print("模型评估结果")
    print("=" * 50)

    # 准确率
    accuracy = np.mean(y_true == y_pred)
    print(f"\n准确率 (Accuracy): {accuracy:.4f}")

    # 分类报告（包含精确率、召回率、F1分数）
    print("\n分类报告 (Classification Report):")
    print(classification_report(y_true, y_pred, target_names=generator.classes))

    # 混淆矩阵
    print("\n混淆矩阵 (Confusion Matrix):")
    cm = confusion_matrix(y_true, y_pred)

    # 保存混淆矩阵为CSV文件
    cm_df = pd.DataFrame(cm,
                         index=generator.classes,
                         columns=generator.classes)
    cm_df.to_csv('confusion_matrix_ae_double_flowers.csv', index=True, encoding='utf-8-sig')
    print("混淆矩阵已保存到 confusion_matrix_ae_double_flowers.csv")

    # 可视化混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=generator.classes,
                yticklabels=generator.classes)
    plt.title('混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('confusion_matrix_ae_double_flowers.png')
    plt.show()

    return y_true, y_pred, y_pred_probs


# 在验证集上评估模型
y_true, y_pred, y_pred_probs = evaluate_model(model, test_generator)

# 绘制训练历史
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Val'], loc='upper left')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Val'], loc='upper left')
plt.tight_layout()
plt.savefig('training_history_double_flowers.png')
