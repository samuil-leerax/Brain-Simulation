import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Проверка того что есть видеокарта
print(torch.cuda.is_available())   # Should be True
print(torch.cuda.get_device_name(0))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Класс нейронной сети, здесь структора сетки
class SimpleNeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        # Инициализация родительского класса
        super(SimpleNeuralNetwork, self).__init__()
        # структура сети
        self.fc1 = nn.Linear(input_size, hidden_size)
        # relu нужна чтобы добавить нелинейность, если ниже 0 то обнуляет
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    #Я понял что тут я сам указываю в каком порядке передеются данные по слоям, это интересно

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
    

# Параметры сети
input_size = 2
hidden_size = 10_000_000
output_size = 1

# Создаем прототип модели
model = SimpleNeuralNetwork(input_size, hidden_size, output_size)
# Загрузка ее на видеокарту
model.to(device)


# Измерение ошибки
criterion = nn.MSELoss()
# Важная штука, она обновляет веса
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Данные для обучения и их преобразование в тензоры и загрузка на видеокарту

x_train = torch.tensor([[1,1], [2,2], [3,4], [6,4], [10,10]], dtype=torch.float32).to(device)
y_train = torch.tensor([[2], [4], [7], [10], [20]], dtype=torch.float32).to(device)

# Создание класса с данными
dataset = TensorDataset(x_train, y_train)
# Разделения данных на батчи(сколько данных будет даваться за раз), и перемешивание их
dataloader = DataLoader(dataset, batch_size=10, shuffle=True)

# Количество эпох
num_epochs = 1000

# цикл обучения
for epoch in range(num_epochs):
    
    # Запрос данных из даталоадера
    for inputs, labels in dataloader:
        # Перемещение данных на видеокарту
        inputs, labels = inputs.to(device), labels.to(device)
        # Проход с данными по нейросети
        outputs = model(inputs)
        # Вычисление ошибки
        loss = criterion(outputs, labels)

        # Очистка градиентов
        optimizer.zero_grad()
        # обратный проход
        loss.backward()
        # обновление весов
        optimizer.step()

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# Сохранение модели
torch.save(model.state_dict(), 'simple_nn.pth')