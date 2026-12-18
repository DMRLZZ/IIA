# MountainCar-v0: Q-learning vs. Expected SARSA

Trabajo de Introducción a la Inteligencia Artificial · UMH · David Morales

Comparo dos agentes tabulares con un agente aleatorio en MountainCar de Gymnasium. El estado (posición y velocidad) se discretiza en una rejilla de 20 × 20. Las acciones son empujar a la izquierda, no empujar y empujar a la derecha. El objetivo es llegar a la meta en el menor número de pasos.

- **Q-learning** actualiza la tabla con el mejor valor estimado del estado siguiente.
- **Expected SARSA** usa el valor esperado bajo la política ε-voraz que explora durante el entrenamiento.
- **Aleatorio** elige las tres acciones con la misma probabilidad.

Los dos métodos se implementan en NumPy, sin Stable-Baselines3. Expected SARSA se introdujo como extensión de SARSA; véase [van Seijen et al. (2009)](https://doi.org/10.1109/ADPRL.2009.4927542).

## Resultados de las ejecuciones incluidas

| Agente | Semillas | Retorno de evaluación (media ± DE) | Éxito medio |
| --- | ---: | ---: | ---: |
| Q-learning | 5 | −174,6 ± 10,1 | 79 % |
| Expected SARSA | 5 | −170,2 ± 18,4 | 70 % |
| Aleatorio | 1 | −200,0 ± 0,0 | 0 % |

Los agentes entrenados se evalúan sin exploración en 30 episodios por semilla. El agente aleatorio conserva su política. Expected SARSA obtuvo mejor retorno medio en estas ejecuciones; Q-learning llegó a la meta con más frecuencia. Cinco semillas, y solo una para el baseline, no permiten concluir que un método sea superior en general. La dispersión del baseline no es una estimación entre varias semillas. No se incluye una ablación de *reward shaping*.

## Reproducir

Verificado en Windows con Python 3.12. No requiere GPU. Desde la raíz:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/make_figures.py
```

En macOS/Linux, usa `.venv/bin/python` en las dos últimas líneas. El generador lee los **61 JSON** de `results/raw/` y regenera la [tabla](results/summary.csv) y las cuatro figuras: [curvas de aprendizaje](figures/fig1_curvas_aprendizaje.png), [barrido de alfa](figures/fig2_barrido_alpha.png), [barrido de gamma](figures/fig3_barrido_gamma.png) y [mapa de valores y política](figures/fig4_mapa_v_politica.png). No vuelve a entrenar ni modifica los JSON.

Para entrenar desde cero sin escribir sobre los datos del informe, usa estos comandos con el Python del entorno:

```text
python scripts/run_experiment.py --config configs/main.yaml --out resultados-nuevos
python scripts/run_experiment.py --config configs/sweep_alpha.yaml --out resultados-nuevos
python scripts/run_experiment.py --config configs/sweep_gamma.yaml --out resultados-nuevos
```

La entrega conserva 11 ejecuciones principales, 30 de alfa (cinco valores, tres semillas por agente) y 20 de gamma (cinco valores, dos semillas por agente). El YAML principal también permite ejecutar el baseline en las otras cuatro semillas; esas ejecuciones nuevas no forman parte de la tabla entregada.

## Archivos
- `src/mcar_rl/`: discretización, agentes y bucle de entrenamiento/evaluación.
- `configs/`: parámetros y semillas de los experimentos en YAML.
- `scripts/`: ejecución de experimentos y generación de figuras, tabla y demo.
- `results/` y `figures/`: datos crudos y resultados.
