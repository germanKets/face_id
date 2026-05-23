import cv2
import os


# Функция для проверки существования файлов
def load_cascade(path):
    if not os.path.exists(path):
        print(f"Ошибка: Файл {path} не найден в папке со скриптом!")
        return None
    return cv2.CascadeClassifier(path)


# Загрузка каскадов
face_cascade = load_cascade('haarcascade_frontalface_default.xml')
eye_cascade = load_cascade('haarcascade_eye.xml')
nose_cascade = load_cascade('haarcascade_mcs_nose.xml')
mouth_cascade = load_cascade('haarcascade_mcs_mouth.xml')

# Если какой-то файл не загрузился, останавливаем программу
if not all([face_cascade, eye_cascade, nose_cascade, mouth_cascade]):
    exit()

# Попробуйте сменить 0 на 1, если камера не запускается
cap = cv2.VideoCapture(0)

print("Нажмите 'q' для выхода")

while True:
    ret, img = cap.read()

    # ПРОВЕРКА: Если кадр пустой (ваша прошлая ошибка), выходим из цикла
    if not ret or img is None:
        print("Не удалось получить изображение с камеры. Проверьте подключение или разрешения.")
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Поиск лиц
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Рисуем рамку лица (синяя)
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(img, 'Face', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Область лица для поиска деталей
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = img[y:y + h, x:x + w]

        # 2. Поиск глаз (зеленые)
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10)
        for (ex, ey, ew, eh) in eyes:
            # Глаза обычно в верхней половине лица
            if ey < (h / 2):
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

        # 3. Поиск носа (красный)
        nose = nose_cascade.detectMultiScale(roi_gray, 1.3, 10)
        for (nx, ny, nw, nh) in nose:
            # Нос обычно в центре лица
            if (h / 4) < ny < (h * 3 / 4):
                cv2.rectangle(roi_color, (nx, ny), (nx + nw, ny + nh), (0, 0, 255), 2)

        # 4. Поиск рта (желтый)
        mouth = mouth_cascade.detectMultiScale(roi_gray, 1.5, 15)
        for (mx, my, mw, mh) in mouth:
            # Рот всегда в нижней части лица
            if my > (h * 2 / 3):
                cv2.rectangle(roi_color, (mx, my), (mx + mw, my + mh), (0, 255, 255), 2)

    # Отображение результата
    cv2.imshow('Face Detection System', img)

    # Выход по клавише 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Освобождаем ресурсы
cap.release()
cv2.destroyAllWindows()





















