from V1_class import RidgeModel

parametres = ['EXCHCD','SICCD','NCUSIP','TICKER', 'VOL','RET','BID','ASK','CFACPR'] # Måste matcha exakt rubriker i CRSP - kolla datafilen
time_span = ['2017-01-31', '2023-02-28'] # Måste matcha exakta datum - hitta två datum under dates (i CRSP) som du vill hämta från
dt = 3 # Hur många månader fram ska modellen förutspå?

Test = RidgeModel() # initierar modell - nu har vi ett klassobjekt som heter Test!

Test.chooseParametres(parametres, time_span, dt)
Test._prepareRidge() # Testar matris- och array-konstruktionen

print('Vår matris:')
print(Test.X) # Visar hur vår matris ser ut

print('Korrekta mätvärden:')
print(Test.y)

print(Test.X.shape) # Jämför size
print(len(Test.y))
