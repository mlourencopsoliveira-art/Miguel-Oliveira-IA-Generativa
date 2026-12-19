# [A02] Machine Learning - Avaliação de modelos
## Respostas da auditoria do modelo de churn

### 1. Olhando além da Acurácia

**Qual foi o Recall da classe de quem cancelou (1)?**
O Recall da classe cancelou foi 0,63 no corte padrão de 0,50. Isso quer dizer que, de todos os clientes que realmente cancelaram na base de teste, o modelo identificou 63% e deixou 37% passarem sem aviso.

**Por que olhar só para a acurácia pode enganar?**
Porque a base é desbalanceada: 65% dos clientes ficam e 35% cancelam. Um modelo preguiçoso que previsse "ninguém cancela" já acertaria 65% e pareceria bom na acurácia, mas não pegaria nenhum cancelamento, que é justamente o que a empresa quer evitar. Por isso olhamos o recall da classe cancelou e o ROC AUC, que foi 0,848, mostrando boa capacidade de separar quem cancela de quem fica.

### 2. Testando a Estabilidade com Validação Cruzada

**O modelo manteve um desempenho parecido nas 5 rodadas ou variou bastante?**
Manteve desempenho parecido. Os ROC AUC das 5 rodadas foram 0,830, 0,825, 0,855, 0,857 e 0,824, com média 0,838 e desvio padrão de apenas 0,015. Como a variação é pequena, o desempenho não foi sorte de uma divisão só entre treino e teste, o modelo é estável.

### 3. Enxergando os Erros na Matriz de Confusão

**Quantos clientes que realmente cancelaram passaram batido pelo modelo (Falsos Negativos)?**
Foram 78 falsos negativos na base de teste de 600 clientes. De 210 clientes que cancelaram, o modelo acertou 132 e deixou 78 passarem sem aviso. A imagem da matriz está no arquivo matriz_auditoria.png.

### 4. Bônus: Mexendo na Régua de Decisão (Threshold)

**O que mudou no Recall e na Precisão quando baixamos o limite para 0,35?**
O Recall da classe cancelou subiu de 0,63 para 0,76, e os falsos negativos caíram de 78 para 50. Em compensação, a Precisão caiu de 0,71 para 0,65, porque o modelo passou a marcar mais clientes como risco, incluindo alguns que ficariam de qualquer jeito (falsos positivos subiram para 87).

**Faz sentido fazer isso para tentar reter clientes?**
Faz sentido. Para uma ação de retenção, o erro mais caro é deixar de abordar quem está prestes a cancelar. Abordar alguns clientes a mais com uma oferta custa pouco perto de perder um cliente. Por isso recomendamos o modelo de volta com o threshold ajustado para 0,35.

### Conclusão

Recomendamos colocar o modelo de volta com o threshold ajustado para 0,35. O modelo é estável (validação cruzada ROC AUC média 0,838, desvio padrão 0,015) e, com o corte menor, o recall da classe cancelou sobe de 0,63 para 0,76 e os falsos negativos caem de 78 para 50, reduzindo os cancelamentos não detectados, que é o erro mais caro para a operadora.
