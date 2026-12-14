import cv2
import numpy as np


def increase_brightness_opencv(image_path, value=95):
    """
    使用 OpenCV 提高图片亮度
    :param image_path: 输入图片的路径
    :param value: 亮度增加的值，默认为 50
    :return: 提高亮度后的图片
    """
    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: 无法读取图片 {image_path}")
        return None
    # 将图片转换为浮点型以避免溢出问题
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # 增加亮度通道的值
    v = np.clip(v.astype(int) + value, 0, 255).astype(np.uint8)
    # 合并通道
    hsv = cv2.merge((h, s, v))
    # 转换回 BGR 颜色空间
    brightened_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return brightened_img


image_path = "enhanced_output1.jpg"
brightened_img = increase_brightness_opencv(image_path)
if brightened_img is not None:
    # 显示图片
    cv2.imshow('Brightened Image', brightened_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    # 保存图片
    output_path = "input3.jpg"
    cv2.imwrite(output_path, brightened_img)
    print(f"处理后的图片已保存至: {output_path}")
