# Sayaç-TR · Ne zaman inceleme istemeliyiz?

**v1.0.0** · [English](README.md) · [Sunum](index.html) · [Deney ayarları](experiment.json)

Geçen ay sayaç 9987,500 kWh gösteriyordu. Bugün ekranda 12,250 kWh yazıyor. Bu iki fotoğrafı gören bir görevli, aradaki farkı doğrudan faturaya yazabilir mi?

İlk bakışta iki sayıyı çıkarmak yeterli gibi görünüyor. Fakat endeksin neden düştüğünü bilmiyoruz. Belki kayıt hatalı, belki de sayaç en yüksek değerine ulaşıp sıfırlandı. Mutlak farkı almak, kayıtta karşılığı olmayan 9975,250 kWh tüketim yazmak olurdu. Bu durumda doğru karar, birinden kaydı kontrol etmesini istemek.

Şimdi nota tek bir cümle ekleyelim. “Sayaç 10000 sınırında bir kez sıfırlandı.” Artık sıfırlanmadan önce 12,500 kWh, sonrasında 12,250 kWh tüketildiğini hesaplayabiliyoruz. Toplam **24,750 kWh**. Rakamlar aynı kalsa da bir cümle kararımızı değiştirdi.

Bu projede küçük bir dil modelinin kısa bir Türkçe notu okuyup bu ayrımı yapıp yapamadığını araştırdım. Altı yapılandırmayı Hugging Face ZeroGPU üzerinde çalıştırdım. Sunumu açıp **Türkçe** ve ardından **Sunumu aç** seçeneklerine tıklayabilirsin. Yön tuşlarıyla ilerleyebilir, Esc ile rapora dönebilirsin.

## Veriyi nasıl oluşturdum?

Bir sayaç endeksi, o ana kadar biriken enerjiyi gösterir. Bir dönemdeki tüketimi bulmak için hangi endeksin önce, hangisinin sonra ölçüldüğünü bilmemiz gerekir. Önce bu olayları kodla ürettim. Sonra her olayı bir sayaç notuna çevirdim. Böylece sonucu bildiğim bir hesabı farklı cümlelerle sorabildim. Tümü sentetik olan kayıtlarda gerçek müşteri mesajı, kimlik bilgisi veya fatura kullanmadım.

Örneğin “Bu ay sayaç 4572,750 gösteriyor. Geçen ay 4510,250 idi.” notunda güncel değer önce geliyor. Beklenen komut `F21`. İkinci sayıyı başlangıç ve ilk sayıyı bitiş alıyoruz. Python hesabı tam sayı Wh ile yapıyor. 4.572.750 − 4.510.250 = 62.500 Wh, yani 62,5 kWh. Sonuç `WH=62500` oluyor.

| Alan | Ne anlatıyor? |
|---|---|
| `text` | Modele sabit Türkçe yönergeyle birlikte verilen kısa not |
| `uid`, `kind`, `frame` | Aynı olayı koşular arasında bulmaya yarayan kimlik, senaryo ve cümle kalıbı |
| `start`, `end`, `other_start`, `other_end` | Birinci ve varsa ikinci dilimin Wh cinsinden endeksleri |
| `roll`, `factor`, `fix`, `alt` | Devir kapasitesi, çarpan, onaylı düzeltme ve çelişen diğer okuma |
| `gold`, `bad` | Beklenen sonuç ve üreticinin hazırladığı hatalı örnek. DPO için ayrı komut çiftleri oluşturuldu |

Değerlendirmede model yalnızca yönergeyi ve notu görür. Doğru sonucun ne olduğunu Python, ayrı tutulan referans alanlarından bilir. Modelin komutunu çalıştırdıktan sonra tam miktarı veya inceleme gerekçesini karşılaştırırız.

| Komut | Beklenen işlem |
|---|---|
| `F12`, `F21` | Kronolojik farkı al. Sonuç negatifse `KONTROL=AZALMA` döndür |
| `M12`, `M21` | Farkı üçüncü sayı olan çarpanla çarp |
| `R12`, `R21` | Bir devir için üçüncü sayı olan kapasiteyi ekle |
| `D12`, `D21` | İkinci dilimin farkını ilk dilime ekle |
| `C13`, `C23` | Açılış değerini ve üçüncü sıradaki onaylı kapanışı kullan |
| `EKSIK`, `CELISKI` | Eksik okuma veya eşit yetkili çelişen kayıt için inceleme iste |

Her bölümde aynı ağırlıkta on senaryo var. Tam sayı, ters anlatım, ondalık, çarpan, iki dilim, onaylı düzeltme ve sayaç devri miktar gerektiriyor. Eksik okuma, açıklamasız düşüş ve çelişki için inceleme gerekiyor. Bu nedenle 2.000 test sorusunun 1.400’ünde miktar, 600’ünde inceleme bekliyoruz. Gerçek dünyada bu dağılım farklı olabilir.

14.400 kaydın 10.000’i eğitim havuzundaydı. İlk eğitimde 320 kayıt kullandım ve bunların 96’sında endekslerin anlatım sırasını tersine çevirdim. Sonraki üç kol için ayrı 128 kayıttan 256 istem oluşturdum. 1.600 doğrulama kaydından 100 dengeli örnek ve 32 pilot örneği seçtim. Sıra duyarlılığı için dengeli örneklerin 80’inden birer ek anlatım türettim. Testin 2.000, stres bölümünün 800 kaydını altı yapılandırmanın tamamına sordum. Stres bölümünde anlatım, harf biçimi, boşluklar, sayıların büyüklüğü, devir kapasitesi ve çarpan seçenekleri birlikte değişti.

## Bulgular

| Model | Kilitli test | Stres | Gereken 600 kontrolde sayı verdi | Test MAE, kWh |
|---|---:|---:|---:|---:|
| Adaptörsüz BF16 | %0 | %0 | 0* | — |
| BF16 LoRA | %66,35 | %36,75 | 51 | 802,19 |
| NF4 QLoRA | %63,85 | %35,875 | 87 | 106,15 |
| NF4 + ek SFT | %61,85 | %36,375 | 79 | 505,97 |
| NF4 + DPO | %57,35 | %32,625 | 52 | 734,47 |
| NF4 + GRPO | %62,90 | %35,625 | 83 | 275,91 |

\* Adaptörsüz Instruct modeli metin üretti. Hiçbir yanıt tek komut kuralına uymadı. Bu yüzden 0, başlangıç sisteminin bu istemle otomatik karar veremediğini gösteriyor. Genel aritmetik becerisi hakkında çıkarım yapmıyorum.

Doğrulama sırasında seçtiğim NF4 modeli, ana testte BF16’dan 2,50 yüzde puan geride kaldı. NF4 ve BF16 ayrı eğitildiği için bu fark, yalnızca çıkarım sırasında nicemlemenin etkisini ölçmüyor. Beş adaptörün de miktar ürettiği aynı 669 test sorusunda en düşük ortalama mutlak hata NF4’teydi (150,90 kWh). En yüksek doğruluğu veren BF16 aynı alt kümede 1.182,31 kWh hata yaptı. Devir hataları bu ortalamaları büyüttü.

GRPO, NF4’e göre 88 yanlış cevabı düzeltti ve 107 doğru cevabı kaybetti. Fark −0,95 yüzde puan, %95 eşleştirilmiş bootstrap aralığı [−2,30, +0,40] puan. DPO’ya kıyasla 111 ek doğru, yani +5,55 puan elde etti. Bu sonuçlar tek model, bir eğitim tohumu ve belirli bir şablon dağılımına ait.

## İki hatanın sonuçları neden farklı?

NF4, 1.400 sayısal soruda 951 kez miktar verdi. Sayısal kapsamı 951 / 1.400 = %67,93. Bu miktarların 926’sı doğru, 25’i hatalıydı. Gereken incelemelerin 351’inde doğru gerekçeyi seçti. Toplam doğruluk (926 + 351) / 2.000 = %63,85 oldu.

NF4’ün hatalı otomatik kararlarının 87’si de açıklamasız düşüşte gerçekleşti. Bu, tüm incelemelerin %14,5’i ve düşüş örneklerinin %43,5’i. BF16 ise devirlerde 41 yanlış miktar üretti. NF4’te bu sayı beşti. Bir devir hatası binlerce kWh fark yaratabildiği için ortalama hata ile doğruluk farklı hikâyeler anlatıyor.

## Tasarım

1. Sayaç endekslerini, metin sırasını, devirleri, çarpanları ve eksik ya da çelişkili okumaları programatik olarak ürettim. Bölümler arasında ana ifade kalıbını ve endeks çiftini ayırdım. 10.000 eğitim, 1.600 doğrulama, 2.000 test ve 800 stres örneği oluşturdum. SFT için 320, ek eğitimler için ayrı 128 kaynak örneği kullandım. Her ek eğitim kaydı iki anlatımla temsil edildi.
2. Model, 12 komuttan birini seçti. Python, komutu denetledi ve hesaplamaları tam sayı Wh ile yaptı. Örneğin son okuma önce verilirse F21, ilk okuma önce verilirse F12 seçilir. Devir açıkça belirtilmeden endeks düşmüşse doğru çıktı manuel kontrol isteğidir.
3. SFT ile BF16 LoRA ve NF4 QLoRA’yı ayrı ayrı eğittim. 120 adım, üç tur, etkin grup boyutu 8, rank 8, alfa 16 ve 540.672 eğitilebilir parametre kullandım. NF4 eğitiminde ölçülen en yüksek bellek 4.417,98 MiB, BF16’da 4.930,14 MiB oldu.
4. Aynı NF4 adaptöründen üç bağımsız kol başlattım. Ek SFT tercih edilen komuta, DPO çiftler arasındaki tercihe, GRPO ise her istem için dört adayın göreli ödüllerine göre güncellendi. GRPO’da 256 grubun yalnızca 90’ında ödüller farklılaştı.
5. Her kolu sabit model ve veri sürümlerinde aynı istem ve çıktı kurallarıyla değerlendirdim. Ana ölçüt testte NF4 tam eşleşmesiydi. NF4 eksi BF16 karşılaştırmasını önceden belirledim. Diğer karşılaştırmaları ek analiz olarak raporladım.

## Ölçüm ve yeniden denetim

- **Tam eşleşme** tüm kayıtları kapsar. Geçersiz sonuçlar yanlıştır. **Hatalı otomatik karar** kontrol gerekli olduğu halde miktar üretmektir. **Yanlış miktar** sayı gereken soruda yanlış tüketim bildirmektir.
- **MAE** sayısal sonuç beklenen ve verilen sorulardaki ortalama mutlak hatadır. Modeller farklı sorularda sayı üretebildiği için ortak alt kümedeki hata ayrıca gösterilir.
- **İkili fark** karşılaştırılan modelin doğruluğu eksi referans doğruluğudur. Soru çiftlerini birlikte tutarak yerine koymalı 2.000 bootstrap tekrarı kullandım. Sıralı ortalamaların 50. ve 1.950. değerlerini aralık olarak aldım. Hesaplama tohumu 42. Şablonların tekrarlanması yeni anlatımlar için belirsizliğin olduğundan dar görünmesine yol açabilir.
- **Süre** tek gözlemden gelir. 49,15 saniye ek SFT ve DPO’nun ortak deney süresidir. GRPO’nun 48,13 saniyesine örnekleme ve ara değerlendirme dahildir. Parasal maliyet ölçülmedi.

| Dosya | İçerik |
|---|---|
| index.html | İngilizce ve Türkçe etkileşimli rapor ile yedi bölümlük sunum |
| metrics.csv | 12 model ve bölüm birleşiminin sonuçları |
| scenarios.csv | On senaryoda 120 sonuç satırı |
| paired.csv | Her bölümde 15 eşleştirilmiş karşılaştırma, oran ölçeğinde farklar ve aralıklar |
| patterns.csv | Aynı senaryo, beklenen tür ve altı modelin hata durumuna göre toplu sayımlar |
| experiment.json | Model, veri, sürümler, hiperparametreler, süreler ve dosya özetleri |
| verify.py | Python standart kütüphanesiyle toplu ölçüm kontrolleri |

Dosyalar aynı klasördeyken Python 3.10 ve üzerinde `python verify.py` komutu toplu sayımlardan doğruluk, hata türleri ve eşleşme sayılarını yeniden hesaplar. MAE için yayımlanan toplam mutlak hata ve paydayı kontrol eder. Ham model üretimini, güven sınırlarını veya ortak MAE’yi yeniden oluşturmaz.

## Sınırlar ve sonraki deney

Sentetik sorular gerçek müşteri sıklıklarını temsil etmiyor. Ters anlatıma ayrılan tek test kalıbında altı modelin de başarısı sıfırdı. Stres bölümünde tüm modeller basit mutlak fark kuralının %40 başarısının altında kaldı. Otomatik faturalamaya uygunluk gösterilmedi.

Bu sonuçlar, endeks düşüşünde açık devir kanıtı arayan bir kontrolü yeni kalıplarda sınamanın değerli olacağını gösteriyor. Mevcut test bu fikri geliştirmemde rol oynadığı için onu yeni bir test olarak kullanmam.

İngilizce arayüzlü dört deney kodunu `run_sft.py`, `run_dpo.py`, `run_grpo.py` ve `run_locked.py` dosyalarında inceleyebilirsin. Modelin Türkçe yönergesini, örnek kalıplarını ve dosya adlarını korudum. `python demo.py` sunum için yazılmış altı yeni örneği özgün hesaplama koduyla denetler.

Ham test notları, tekil hedefler, model yanıtları ve adaptörler açık pakette yer almıyor. Bu nedenle eğitim uygulamaları için özgün deney girdileri ayrıca gerekiyor. `experiment.json` özgün çalıştırmanın özetlerini, `SHA256SUMS` ise bu sürümün İngilizce kopyaları dahil yayıma hazırlanan dosyaların özetlerini içerir.
