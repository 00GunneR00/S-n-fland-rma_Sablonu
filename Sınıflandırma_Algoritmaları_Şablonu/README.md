# Iris Sınıflandırma — Karşılaştırmalı Makine Öğrenmesi

Bu depo, **Iris** veri kümesi üzerinde birden fazla sınıflandırma algoritmasını karşılaştıran bir Python çalışmasını içerir. Aşağıdaki modeller eğitilir ve test edilir:

- **Lojistik Regresyon**
- **K‑En Yakın Komşu (KNN)**
- **Destek Vektör Makineleri (SVM, RBF çekirdeği)**
- **Naive Bayes (GaussianNB)**
- **Karar Ağacı (Entropy)**
- **Rastgele Orman (RandomForest, Entropy)**
- **Gradient Boosting**

Veri ölçekleme için **StandardScaler**, değerlendirme için **Confusion Matrix** (karmaşıklık matrisi) kullanılır. Örnek ROC eğrisi gösterimi için bir **One‑vs‑Rest** (OvR) yaklaşımı ayrıca README’de açıklanmıştır.

---

## Proje Yapısı

```
.
├── Iris.xls          # Veri kümesi (Excel)
├── sablon.py         # Tüm eğitim/değerlendirme akışı
└── README.md         # Bu dosya
```

> **Not:** `Iris.xls` dosyası klasik Iris veri setinin Excel versiyonudur. Son sütun genellikle sınıf/etiket bilgisini içerir (ör. *Iris-setosa*, *Iris-versicolor*, *Iris-virginica*).

---

## Kurulum

1) Python 3.10+ önerilir. Sanal ortam kurun (opsiyonel ama tavsiye edilir):

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

2) Gerekli paketleri yükleyin:

```bash
pip install -U numpy pandas matplotlib scikit-learn openpyxl
```

> `openpyxl`, `read_excel` için Excel motoru olarak kullanılır.

---

## Nasıl Çalıştırılır?

```bash
python sablon.py
```

Komut dosyası şunları yapar:

1. `Iris.xls` dosyasını okur.
2. İlk 4 sütunu özellikler (**X**), son sütunu hedef/etiket (**y**) olarak ayırır.
3. Veriyi **%67 eğitim / %33 test** olacak şekilde böler (`random_state=5`).
4. **StandardScaler** ile eğitim verisine fit edip hem eğitimi hem test verisini ölçeklendirir.
5. Yukarıdaki tüm sınıflandırıcıları eğitir ve test setinde **confusion matrix** çıktısını verir.

Çıktılar terminale yazdırılır. İsterseniz sonuçları bir tablo veya görsel olarak kaydetmek için küçük eklemeler yapabilirsiniz (aşağıdaki “İsteğe Bağlı İyileştirmeler” bölümüne bakın).

---

## Kodun Önemli Noktaları

- **Özellik/Etiket Ayırma**  
  ```python
  x = data.iloc[:, :4].values     # sepal_length, sepal_width, petal_length, petal_width
  y = data.iloc[:, 4].values      # sınıf sütunu (1D vektör)
  ```
  > Orijinal betikte `data.iloc[:,4:].values` 2D (n,1) döndürür. Birçok sklearn sınıflandırıcısı 1D dizi bekler; bu nedenle `data.iloc[:, 4].values` (1D) tercih edilir.

- **Ölçekleme**  
  ```python
  scaler = StandardScaler()
  X_train = scaler.fit_transform(x_train)
  X_test  = scaler.transform(x_test)
  ```

- **Modeller**  
  LogisticRegression, KNeighborsClassifier, SVC(RBF), GaussianNB, DecisionTreeClassifier, RandomForestClassifier, GradientBoostingClassifier uygulanır.

- **Değerlendirme**  
  Her model için `confusion_matrix(y_test, y_pred)` yazdırılır.

---

## Çok Sınıflı ROC Eğrisi Hakkında

Iris veri seti **çok sınıflıdır** (3 sınıf). `sklearn.metrics.roc_curve`, **binary** etiketler için doğrudan kullanılır. Çok sınıflı bir problemde ROC için **One‑vs‑Rest (OvR)** ya da **One‑vs‑One** yaklaşımı gereklidir. Aşağıda OvR için örnek kod verilmiştir.

> **Neden gerekli?** Orijinal betikteki şu kısım çok sınıflı etikete doğrudan ROC uyguladığı için hataya yol açabilir:
> ```python
> y_proba = rfc.predict_proba(X_test)
> fpr, tpr, thold = metrics.roc_curve(y_test, y_proba[:,0], pos_label='e')  # Çok sınıflı veri için uygun değil
> ```

### Örnek: One‑vs‑Rest ile ROC (RandomForest)

```python
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
from sklearn.multiclass import OneVsRestClassifier
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# y'yi binarize et (OvR)
classes = np.unique(y_train)  # örn: ['Iris-setosa','Iris-versicolor','Iris-virginica']
y_train_bin = label_binarize(y_train, classes=classes)
y_test_bin  = label_binarize(y_test,  classes=classes)

# OvR ile model
ovr_clf = OneVsRestClassifier(RandomForestClassifier(n_estimators=100, random_state=5))
ovr_clf.fit(X_train, y_train_bin)

# Sınıf başına ROC
y_score = ovr_clf.predict_proba(X_test)

fpr = dict(); tpr = dict(); roc_auc = dict()
for i, cls in enumerate(classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

print("Sınıf başına AUC:", {cls: round(roc_auc[i], 4) for i, cls in enumerate(classes)})
```

> İsterseniz `matplotlib` ile sınıf başına ROC eğrilerini çizebilirsiniz.

---

## Örnek Çıktı (Temsili)

> Gerçek çıktılar veri bölünmesine göre değişir.
```
LogisticRegression — Confusion Matrix
[[16  0  0]
 [ 0 14  2]
 [ 0  1 17]]

KNN — Confusion Matrix
[[16  0  0]
 [ 0 14  2]
 [ 0  1 17]]

SVC (RBF) — Confusion Matrix
[[16  0  0]
 [ 0 15  1]
 [ 0  0 18]]

...
```

---

## İsteğe Bağlı İyileştirmeler

1. **Karmaşıklık Matrisi Isı Haritası (Heatmap)**  
   Aşağıdaki yardımcı fonksiyon ile her modelin matrisini görselleştirebilirsiniz:
   ```python
   import matplotlib.pyplot as plt
   import numpy as np

   def plot_confusion_matrix(cm, classes, title="Confusion Matrix"):
       fig = plt.figure()
       plt.imshow(cm, interpolation='nearest')
       plt.title(title)
       plt.colorbar()
       tick_marks = np.arange(len(classes))
       plt.xticks(tick_marks, classes, rotation=45)
       plt.yticks(tick_marks, classes)
       plt.tight_layout()
       plt.ylabel('Gerçek Etiket')
       plt.xlabel('Tahmin Edilen Etiket')
       return fig
   ```

2. **Doğruluk/Skor Tablosu**  
   Her modelin `accuracy_score`, `precision`, `recall`, `f1` gibi metriklerini toplayıp bir tablo halinde yazdırabilirsiniz.

3. **Rastgele Tohum ve Tekrarlanabilirlik**  
   Tüm modellerde `random_state` ayarlayarak ve `train_test_split`te sabit tohum kullanarak sonuçların tekrarlanabilirliğini artırabilirsiniz.

4. **Model Hiperparametre Araması**  
   `GridSearchCV` veya `RandomizedSearchCV` ile en iyi hiperparametreleri keşfedebilirsiniz.

---

## Bilinen Notlar / Uyarılar

- **Etiket Dizisi (y) Boyutu:** `y = data.iloc[:, 4]` (1D) kullanmanızı öneririz. 2D (n,1) kullanımı bazı sklearn API’lerinde uyarı/hata üretebilir.
- **ROC (Çok Sınıf):** Çok sınıflı ROC için OvR/OvO kullanılmalıdır; doğrudan `roc_curve(y_true, y_proba)` çalışmaz.
- **Sınıf İsimleri:** Excel dosyanızdaki sınıf isimleri **string** ise tüm modellerle çalışır. Ancak sayısal kodlamayı tercih ederseniz `LabelEncoder` kullanabilirsiniz.

---

## Lisans

Bu proje MIT lisansı ile lisanslanmıştır. Detaylar için `LICENSE` dosyasını ekleyebilirsiniz.
