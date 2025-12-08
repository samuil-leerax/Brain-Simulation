import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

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
hidden_size = 10
output_size = 1

# Создаем прототип модели
model = SimpleNeuralNetwork(input_size, hidden_size, output_size)

# Измерение ошибки
criterion = nn.MSELoss()
# Важная штука, она обновляет веса
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Данные для обучения и их преобразование в тензоры
x_train = torch.tensor([[1,1], [2,2], [3,4], [6,4], [10,10]], dtype=torch.float32)
y_train = torch.tensor([[2], [4], [7], [10], [20]], dtype=torch.float32)

# Создание класса с данными
dataset = TensorDataset(x_train, y_train)
# Разделения данных на батчи(сколько данных будет даваться за раз), и перемешивание их
dataloader = DataLoader(dataset, batch_size=10, shuffle=True)

num_epochs = 1000

for epoch in range(num_epochs):
    for inputs, labels in dataloader:
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

torch.save(model.state_dict(), 'simple_nn.pth')