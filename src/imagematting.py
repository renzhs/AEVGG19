import cv2
import numpy as np
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from modelscope.outputs import OutputKeys
import os
import glob

model_paths = {
    "universal": {'path': 'damo/cv_unet_universal-matting', 'task': Tasks.universal_matting},
    "people": {'path': 'damo/cv_unet_image-matting', 'task': Tasks.portrait_matting},
}

default_model = list(model_paths.keys())[0]
default_model_info = model_paths[default_model]
loaded_models = {default_model: pipeline(default_model_info['task'], model=default_model_info['path'])}


class ModelLoader:
    def __init__(self):
        self.loaded_models = {default_model: loaded_models[default_model]}

    def load_model(self, model_name):
        if model_name not in self.loaded_models:
            model_info = model_paths[model_name]
            model_path = model_info['path']
            task_group = model_info['task']

            self.loaded_models[model_name] = pipeline(task_group, model=model_path)
        return self.loaded_models[model_name]

def convert_image_to_white_background(image_path: str = None, image: np.ndarray | None = None):
    try:
        if image_path is not None:
            img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        elif image is not None:
            img = image
        else:
            raise ValueError("Either image_path or image must be provided.")

        if img.shape[2] == 4:
            alpha_channel = img[:, :, 3]
            rgb_channels = img[:, :, :3]

            alpha_channel_3d = alpha_channel[:, :, np.newaxis] / 255.0
            alpha_channel_3d = np.repeat(alpha_channel_3d, 3, axis=2)

            white_background_image = np.ones_like(rgb_channels, dtype=np.uint8) * 255

            foreground = cv2.multiply(rgb_channels, alpha_channel_3d, dtype=cv2.CV_8UC3)
            background = cv2.multiply(white_background_image, 1 - alpha_channel_3d, dtype=cv2.CV_8UC3)

            final_img = cv2.add(foreground, background)
        else:
            final_img = img
        return final_img
    except Exception as e:
        print(f'Error: {e}')
        return None

def matting_img(imagePath):
    for img_path in glob.glob(os.path.join(imagePath, '*.[jp][pn]g')):
        img=cv2.imread(img_path)
        if img is not None:
            model_loader = ModelLoader()
            selected_model = model_loader.load_model('universal')
            final_img = convert_image_to_white_background(image=img)
            result = selected_model(final_img)
            cv2.imwrite(os.path.join('datasets/alpha', img_path.split('/')[-1].split('\\')[-1].split('.')[0] + '_alpha.jpg'), result[OutputKeys.OUTPUT_IMG][:, :, 3])

def matting_single_img(image):
    model_loader = ModelLoader()
    selected_model = model_loader.load_model('universal')
    final_img = convert_image_to_white_background(image=image)
    result = selected_model(final_img)
    return result[OutputKeys.OUTPUT_IMG][:, :, 3]
def matting_foreground_single_img(image):
    model_loader = ModelLoader()
    selected_model = model_loader.load_model('universal')
    final_img = convert_image_to_white_background(image=image)
    result = selected_model(final_img)

    alpha = result[OutputKeys.OUTPUT_IMG][:, :, 3]  # Alpha通道
    rgb = image[:, :, :3]  # 原始RGB

    alpha_3d = alpha[:, :, np.newaxis].astype(np.float32) / 255.0
    alpha_3d = np.repeat(alpha_3d, 3, axis=2)

    foreground = (rgb * alpha_3d).astype(np.uint8)
    return foreground

if __name__ == '__main__':
    matting_img('data/train')

