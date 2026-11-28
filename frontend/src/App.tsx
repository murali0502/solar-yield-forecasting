import { type FormEvent, useEffect, useState } from "react";
import {
  AreaChart,
  Area,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";
const FORECAST_YEAR = 2026;
const CLOUD_SCENARIOS = [0, 30, 60, 100];
const MODELS = [
  { key: "hybrid", name: "Hybrid", color: "var(--hybrid)" },
  { key: "xgboost", name: "XGBoost", color: "var(--xgboost)" },
  { key: "tcn", name: "TCN", color: "var(--tcn)" },
] as const;

const MONTHS = [
  { value: 1, label: "January" },
  { value: 2, label: "February" },
  { value: 3, label: "March" },
  { value: 4, label: "April" },
  { value: 5, label: "May" },
  { value: 6, label: "June" },
  { value: 7, label: "July" },
  { value: 8, label: "August" },
  { value: 9, label: "September" },
  { value: 10, label: "October" },
  { value: 11, label: "November" },
  { value: 12, label: "December" },
];

type PredictionResponse = {
  hours: number[];
  irradiance: number[];
  xgboost: number[];
  tcn: number[];
  hybrid: number[];
  totals_kwh: {
    xgboost: number;
    tcn: number;
    hybrid: number;
  };
};

type ChartPoint = {
  hour: string;
  xgboost: number;
  tcn: number;
  hybrid: number;
  irradiance: number;
};

type ScenarioResult = {
  cloudCover: number;
  hybrid: number;
};

type ModelMetrics = {
  mae: number;
  rmse: number;
  r2: number;
};

type PerformanceMetrics = {
  xgboost: ModelMetrics;
  tcn: ModelMetrics;
  hybrid: ModelMetrics;
};

function App() {
  // ============================================================
  // INPUT STATE
  // ============================================================

  const [month, setMonth] = useState(5);
  const [day, setDay] = useState(30);

  const [temperature, setTemperature] = useState("30");
  const [humidity, setHumidity] = useState(60);
  const [cloudCover, setCloudCover] = useState(20);
  const [windSpeed, setWindSpeed] = useState("3");

  const [dayOfYearInput, setDayOfYearInput] = useState("150");

  // ============================================================
  // THEME STATE
  // ============================================================

  const [theme, setTheme] = useState<"dark" | "light">(() => {
    const savedTheme = localStorage.getItem("solar-theme");

    return savedTheme === "light" ? "light" : "dark";
  });

  // ============================================================
  // APPLICATION STATE
  // ============================================================

  const [prediction, setPrediction] =
    useState<PredictionResponse | null>(null);

  const [loading, setLoading] = useState(false);
  const [forecastInputs, setForecastInputs] = useState({ month, day, cloudCover });

  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  const [error, setError] = useState("");

  const [scenarioResults, setScenarioResults] =
    useState<ScenarioResult[]>([]);

  const [scenarioLoading, setScenarioLoading] =
    useState(false);

  const [performanceMetrics, setPerformanceMetrics] =
    useState<PerformanceMetrics | null>(null);

  // ============================================================
  // APPLY THEME
  // ============================================================

  useEffect(() => {
    localStorage.setItem(
      "solar-theme",
      theme
    );

    document.documentElement.setAttribute(
      "data-theme",
      theme
    );
  }, [theme]);

  // ============================================================
  // DATE HELPERS
  // ============================================================

  function getDaysInMonth(
    selectedMonth: number
  ): number {
    return new Date(
      FORECAST_YEAR,
      selectedMonth,
      0
    ).getDate();
  }

  function calculateDayOfYear(
    selectedMonth: number,
    selectedDay: number
  ): number {
    const date =
      Date.UTC(FORECAST_YEAR, selectedMonth - 1, selectedDay);

    const startOfYear =
      Date.UTC(FORECAST_YEAR, 0, 1);

    return (
      Math.floor(
        (date - startOfYear) /
        (1000 * 60 * 60 * 24)
      ) + 1
    );
  }

  function getDateFromDayOfYear(
    selectedDayOfYear: number
  ): {
    month: number;
    day: number;
  } {
    const safeDayOfYear =
      Math.min(
        365,
        Math.max(
          1,
          Math.round(
            selectedDayOfYear
          )
        )
      );

    const date =
      new Date(
        FORECAST_YEAR,
        0,
        safeDayOfYear
      );

    return {
      month:
        date.getMonth() + 1,
      day:
        date.getDate(),
    };
  }

  function normalizeNumberInput(
    value: string
  ): string {
    if (value === "") {
      return "";
    }

    // Prevent values such as 025 while still
    // allowing normal decimal input such as 25.5.
    return value.replace(
      /^(-?)0+(?=\d)/,
      "$1"
    );
  }

  const daysInSelectedMonth =
    getDaysInMonth(month);

  const dayOfYear =
    calculateDayOfYear(
      month,
      day
    );

  // Keep Day-of-Year synchronized with
  // the selected calendar date.
  useEffect(() => {
    setDayOfYearInput(
      String(dayOfYear)
    );
  }, [dayOfYear]);

  function handleDayOfYearChange(
    value: string
  ) {
    const digits =
      value.replace(
        /\D/g,
        ""
      );

    setDayOfYearInput(
      digits
    );

    if (digits === "") {
      return;
    }

    const numericValue =
      Number(digits);

    if (
      numericValue >= 1 &&
      numericValue <= 365
    ) {
      const nextDate =
        getDateFromDayOfYear(
          numericValue
        );

      setMonth(
        nextDate.month
      );

      setDay(
        nextDate.day
      );
    }
  }

  function handleDayOfYearBlur() {
    const numericValue =
      Number(dayOfYearInput);

    if (
      !Number.isFinite(
        numericValue
      ) ||
      numericValue < 1
    ) {
      const firstDate =
        getDateFromDayOfYear(1);

      setMonth(
        firstDate.month
      );

      setDay(
        firstDate.day
      );

      setDayOfYearInput("1");
      return;
    }

    const safeValue =
      Math.min(
        365,
        Math.round(
          numericValue
        )
      );

    const nextDate =
      getDateFromDayOfYear(
        safeValue
      );

    setMonth(
      nextDate.month
    );

    setDay(
      nextDate.day
    );

    setDayOfYearInput(
      String(safeValue)
    );
  }

  function handleMonthChange(
    nextMonth: number
  ) {
    const maximumDay =
      getDaysInMonth(
        nextMonth
      );

    setMonth(
      nextMonth
    );

    setDay(
      Math.min(
        day,
        maximumDay
      )
    );
  }

  // ============================================================
  // BACKEND CHECK
  // ============================================================

  useEffect(() => {
    checkBackend();
    loadPerformanceMetrics();
  }, []);

  async function checkBackend() {
    try {
      const response =
        await fetch(
          `${API_URL}/api/health`
        );

      if (!response.ok) {
        throw new Error(
          "Backend health check failed"
        );
      }

      const data =
        await response.json();

      setBackendOnline(
        data.status === "healthy" &&
        data.models_loaded === true
      );
    } catch (err) {
      console.error(err);

      setBackendOnline(false);
    }
  }

  async function loadPerformanceMetrics() {
    try {
      const response = await fetch(
        `${API_URL}/api/metrics`
      );

      if (!response.ok) {
        throw new Error("Metrics request failed");
      }

      const data: any = await response.json();

      /*
       * Use the backend's test-set metrics instead of duplicating
       * evaluation numbers in the frontend.
       */
      const readMetric = (
        model: string,
        metric: "mae" | "rmse" | "r2"
      ): number | null => {
        const modelData =
          data?.test?.[model] ??
          data?.models?.[model]?.test ??
          data?.[model]?.test ??
          data?.[model] ??
          null;

        const value =
          modelData?.[metric] ??
          modelData?.[metric.toUpperCase()] ??
          modelData?.metrics?.[metric] ??
          modelData?.metrics?.[metric.toUpperCase()];

        const numericValue = Number(value);

        return Number.isFinite(numericValue)
          ? numericValue
          : null;
      };

      const xgb = {
        mae: readMetric("xgboost", "mae"),
        rmse: readMetric("xgboost", "rmse"),
        r2: readMetric("xgboost", "r2"),
      };

      const tcn = {
        mae: readMetric("tcn", "mae"),
        rmse: readMetric("tcn", "rmse"),
        r2: readMetric("tcn", "r2"),
      };

      const hybrid = {
        mae: readMetric("hybrid", "mae"),
        rmse: readMetric("hybrid", "rmse"),
        r2: readMetric("hybrid", "r2"),
      };

      if (
        xgb.mae !== null &&
        xgb.rmse !== null &&
        xgb.r2 !== null &&
        tcn.mae !== null &&
        tcn.rmse !== null &&
        tcn.r2 !== null &&
        hybrid.mae !== null &&
        hybrid.rmse !== null &&
        hybrid.r2 !== null
      ) {
        setPerformanceMetrics({
          xgboost: {
            mae: xgb.mae,
            rmse: xgb.rmse,
            r2: xgb.r2,
          },
          tcn: {
            mae: tcn.mae,
            rmse: tcn.rmse,
            r2: tcn.r2,
          },
          hybrid: {
            mae: hybrid.mae,
            rmse: hybrid.rmse,
            r2: hybrid.r2,
          },
        });
      }
    } catch (metricsError) {
      console.error(
        "Performance metrics could not be loaded:",
        metricsError
      );
    }
  }

  // ============================================================
  // PREDICTION
  // ============================================================

  async function handlePredict(
    event: FormEvent
  ) {
    event.preventDefault();

    setLoading(true);
    setError("");
    setPrediction(null);

    try {
      if (
        temperature.trim() === "" ||
        windSpeed.trim() === ""
      ) {
        throw new Error(
          "Please enter temperature and wind speed."
        );
      }

      const temperatureValue =
        Number(temperature);

      const windSpeedValue =
        Number(windSpeed);

      if (
        !Number.isFinite(
          temperatureValue
        ) ||
        !Number.isFinite(
          windSpeedValue
        )
      ) {
        throw new Error(
          "Please enter valid numeric weather values."
        );
      }

      if (
        temperatureValue < -50 ||
        temperatureValue > 60
      ) {
        throw new Error(
          "Temperature must be between -50 °C and 60 °C."
        );
      }

      if (
        windSpeedValue < 0 ||
        windSpeedValue > 50
      ) {
        throw new Error(
          "Wind speed must be between 0 and 50 m/s."
        );
      }

      const payload = {
        day_of_year: dayOfYear,
        temperature:
          temperatureValue,
        humidity: Number(
          humidity
        ),
        cloud_cover: Number(
          cloudCover
        ),
        wind_speed:
          windSpeedValue,
      };

      console.log(
        "Forecast request:",
        payload
      );

      const response =
        await fetch(
          `${API_URL}/api/predict_day`,
          {
            method: "POST",

            headers: {
              "Content-Type":
                "application/json",
            },

            body: JSON.stringify(
              payload
            ),
          }
        );

      if (!response.ok) {
        const message =
          await response.text();

        throw new Error(message);
      }

      const data: PredictionResponse =
        await response.json();

      setPrediction(data);

      /*
       * Run the four cloud-cover scenarios using the
       * same date and weather inputs. This is an
       * additional analysis feature and does not
       * retrain or modify any model.
       */
      setForecastInputs({ month, day, cloudCover });
      setBackendOnline(true);
      void runCloudScenarios(payload);
    } catch (err) {
      console.error(err);


      setError(
        err instanceof Error &&
          err.message &&
          !err.message.includes(
            "Failed to fetch"
          )
          ? err.message
          : "Prediction failed. Make sure the FastAPI backend is running on port 8000."
      );
    } finally {
      setLoading(false);
    }
  }

  // ============================================================
  // CLOUD SCENARIO ANALYSIS
  // ============================================================

  async function runCloudScenarios(
    basePayload: {
      day_of_year: number;
      temperature: number;
      humidity: number;
      cloud_cover: number;
      wind_speed: number;
    }
  ) {
    setScenarioLoading(true);
    setScenarioResults([]);

    try {
      const results = await Promise.all(
        CLOUD_SCENARIOS.map(async (cloudCoverValue) => {
          const response = await fetch(
            `${API_URL}/api/predict_day`,
            {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
              },
              body: JSON.stringify({
                ...basePayload,
                cloud_cover: cloudCoverValue,
              }),
            }
          );

          if (!response.ok) {
            throw new Error(
              `Cloud scenario ${cloudCoverValue}% failed`
            );
          }

          const data: PredictionResponse =
            await response.json();

          return {
            cloudCover: cloudCoverValue,
            hybrid:
              Number(data.totals_kwh.hybrid) || 0,
          };
        })
      );

      setScenarioResults(results);
    } catch (scenarioError) {
      console.error(
        "Cloud scenario analysis failed:",
        scenarioError
      );
      setScenarioResults([]);
    } finally {
      setScenarioLoading(false);
    }
  }

  // ============================================================
  // RESET
  // ============================================================

  function handleReset() {
    setMonth(5);
    setDay(30);

    setTemperature("30");
    setHumidity(60);
    setCloudCover(20);
    setWindSpeed("3");
    setDayOfYearInput("150");

    setPrediction(null);
    setScenarioResults([]);
    setScenarioLoading(false);
    setError("");

    checkBackend();
  }

  // ============================================================
  // CHART DATA
  // ============================================================

  const chartData: ChartPoint[] =
    prediction
      ? prediction.hours.map(
        (hour, index) => ({
          hour: `${String(
            hour
          ).padStart(
            2,
            "0"
          )}:00`,

          xgboost:
            Number(
              prediction.xgboost[
              index
              ]
            ) || 0,

          tcn:
            Number(
              prediction.tcn[
              index
              ]
            ) || 0,

          hybrid:
            Number(
              prediction.hybrid[
              index
              ]
            ) || 0,

          irradiance:
            Number(
              prediction.irradiance[
              index
              ]
            ) || 0,
        })
      )
      : [];


  const peak = chartData.reduce<ChartPoint | undefined>(
    (highest, point) => !highest || point.hybrid > highest.hybrid ? point : highest,
    undefined,
  );
  const forecastDate = `${MONTHS[forecastInputs.month - 1].label} ${forecastInputs.day}`;
  const busy = loading || scenarioLoading;
  const tick = { fill: "var(--muted)", fontSize: 11 };
  const tooltip = {
    background: "var(--surface)",
    border: "1px solid var(--border)",
    borderRadius: 10,
    color: "var(--text)",
  };

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="#overview"><span aria-hidden="true">☀</span> Solar Yield</a>
          <nav aria-label="Dashboard">
            <a href="#forecast">Forecast</a>
            <a href="#scenarios">Scenarios</a>
            <a href="#performance">Model metrics</a>
          </nav>
          <div className="header-actions">
            <span className="api-status" data-online={backendOnline} role="status">
              {backendOnline === null ? "Checking API" : backendOnline ? "API connected" : "API unavailable"}
            </span>
            <button className="theme-toggle" type="button" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
              <span aria-hidden="true">{theme === "dark" ? "☀" : "◐"}</span>
              {theme === "dark" ? "Light" : "Dark"}
            </button>
          </div>
        </div>
      </header>

      <main className="dashboard" id="overview">
        <section className="hero" aria-labelledby="page-title">
          <div>
            <h1 id="page-title">Solar yield<br />forecasting</h1>
            <p>Estimate a full day of solar generation and see how cloud cover affects the forecast.</p>
            <a className="hero-link" href="#forecast">Open forecast <span aria-hidden="true">↓</span></a>
          </div>
          <img className="hero-image" src={`${import.meta.env.BASE_URL}solar-panel-realistic.png`} alt="" />
        </section>

        <section id="forecast" className="workspace" aria-label="Daily forecast">
          <form className="panel forecast-form" onSubmit={handlePredict}>
            <h2>Forecast inputs</h2>
            <p className="section-note">Choose a date and set the weather conditions.</p>

            <fieldset disabled={busy}>
              <legend>Date</legend>
              <div className="date-fields">
                <label>Month
                  <select value={month} onChange={(event) => handleMonthChange(Number(event.target.value))}>
                    {MONTHS.map(({ value, label }) => <option key={value} value={value}>{label}</option>)}
                  </select>
                </label>
                <label>Day
                  <select value={day} onChange={(event) => setDay(Number(event.target.value))}>
                    {Array.from({ length: daysInSelectedMonth }, (_, index) => index + 1).map((value) => (
                      <option key={value} value={value}>{value}</option>
                    ))}
                  </select>
                </label>
                <label>Day of year
                  <input inputMode="numeric" value={dayOfYearInput} onChange={(event) => handleDayOfYearChange(event.target.value)} onBlur={handleDayOfYearBlur} />
                </label>
              </div>
            </fieldset>

            <fieldset disabled={busy}>
              <legend>Weather</legend>
              <div className="weather-fields">
                <label>Temperature (°C)
                  <input type="number" value={temperature} step="any" min="-50" max="60" required onChange={(event) => setTemperature(normalizeNumberInput(event.target.value))} />
                </label>
                <label>Wind speed (m/s)
                  <input type="number" value={windSpeed} step="any" min="0" max="50" required onChange={(event) => setWindSpeed(normalizeNumberInput(event.target.value))} />
                </label>
              </div>

              <label className="range-field">
                <span>Humidity <output>{humidity}%</output></span>
                <input type="range" min="0" max="100" value={humidity} aria-valuetext={`${humidity}%`} onChange={(event) => setHumidity(Number(event.target.value))} />
              </label>
              <label className="range-field">
                <span>Cloud cover <output>{cloudCover}%</output></span>
                <input type="range" min="0" max="100" value={cloudCover} aria-valuetext={`${cloudCover}%`} onChange={(event) => setCloudCover(Number(event.target.value))} />
              </label>
            </fieldset>

            <div className="form-actions">
              <button className="primary-button" type="submit" disabled={busy}>{loading ? "Generating forecast…" : "Generate forecast"}</button>
              <button className="secondary-button" type="button" onClick={handleReset} disabled={busy}>Reset</button>
            </div>
            {error && <p className="error" role="alert">{error}</p>}
          </form>

          <section className="panel forecast-output" aria-labelledby="forecast-title" aria-busy={loading}>
            <div className="panel-heading">
              <div>
                <h2 id="forecast-title">Hourly generation</h2>
                <p className="section-note">24-hour power forecast</p>
              </div>
              {prediction && <span className="forecast-date">{forecastDate}</span>}
            </div>

            <div className="kpis" aria-live="polite">
              <div><span>Hybrid daily yield</span><strong>{prediction ? prediction.totals_kwh.hybrid.toFixed(2) : "—"} <small>kWh</small></strong></div>
              <div><span>Peak power</span><strong>{peak ? Math.round(peak.hybrid) : "—"} <small>W</small></strong></div>
              <div><span>Peak hour</span><strong>{peak?.hour ?? "—"}</strong></div>
            </div>

            <ul className="model-legend" aria-label="Daily model totals">
              {MODELS.map(({ key, name, color }) => (
                <li key={key}><i style={{ background: color }} />{name}
                  {prediction && <strong>{prediction.totals_kwh[key].toFixed(2)} kWh</strong>}
                </li>
              ))}
            </ul>

            <div className="chart">
              {prediction ? (
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={chartData} margin={{ top: 10, right: 18, bottom: 0, left: 0 }}>
                    <defs>
                      <linearGradient id="hybrid-fill" x1="0" x2="0" y1="0" y2="1">
                        <stop offset="0%" stopColor="var(--hybrid)" stopOpacity={0.35} />
                        <stop offset="100%" stopColor="var(--hybrid)" stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid stroke="var(--border)" vertical={false} strokeDasharray="4 5" />
                    <XAxis dataKey="hour" tick={tick} axisLine={false} tickLine={false} minTickGap={24} />
                    <YAxis width={52} tick={tick} axisLine={false} tickLine={false} unit=" W" />
                    <Tooltip contentStyle={tooltip} cursor={{ stroke: "var(--muted)" }} />
                    {MODELS.map(({ key, name, color }) => (
                      <Area key={key} dataKey={key} name={name} type="monotone" unit=" W" stroke={color}
                        strokeWidth={key === "hybrid" ? 3 : 2} fill={key === "hybrid" ? "url(#hybrid-fill)" : "none"}
                        isAnimationActive={false} />
                    ))}
                  </AreaChart>
                </ResponsiveContainer>
              ) : (
                <div className="empty-chart" role="status">
                  <span aria-hidden="true">☀</span>
                  <strong>{loading ? "Generating your forecast…" : "Your forecast appears here"}</strong>
                  <p>{loading ? "Estimating hourly power for the selected day." : "Generate a forecast to compare hourly output across the three models."}</p>
                </div>
              )}
            </div>
          </section>
        </section>

        <div className="analysis-grid">
          <section id="scenarios" className="panel" aria-busy={scenarioLoading}>
            <h2>Cloud-cover scenarios</h2>
            <p className="section-note">Compare daily hybrid yield at four levels of cloud cover.</p>
            <div className="scenario-grid">
              {CLOUD_SCENARIOS.map((cover) => {
                const result = scenarioResults.find((scenario) => scenario.cloudCover === cover);
                return (
                  <div className="scenario" data-selected={Boolean(prediction) && forecastInputs.cloudCover === cover} key={cover}>
                    <span>{cover}% cloud</span>
                    <strong>{result ? result.hybrid.toFixed(2) : "—"} <small>kWh</small></strong>
                  </div>
                );
              })}
            </div>
            <p className="section-note scenario-note" role="status">
              {scenarioLoading ? "Comparing cloud-cover scenarios…" : prediction
                ? `Forecast at ${forecastInputs.cloudCover}% cloud cover: ${prediction.totals_kwh.hybrid.toFixed(2)} kWh.${scenarioResults.length ? "" : " Scenario comparison unavailable."}`
                : "Scenario results load after you generate a forecast."}
            </p>
          </section>

          <section className="panel">
            <h2>Irradiance and power</h2>
            <p className="section-note">Compare estimated irradiance with the hourly hybrid forecast.</p>
            {prediction ? (
              <>
              <ul className="model-legend secondary-legend" aria-label="Comparison chart series">
                <li><i style={{ background: "var(--hybrid)" }} />Hybrid power</li>
                <li><i style={{ background: "var(--xgboost)" }} />Irradiance</li>
              </ul>
              <div className="secondary-chart">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 12, right: 0, bottom: 0, left: 0 }}>
                    <CartesianGrid stroke="var(--border)" vertical={false} strokeDasharray="4 5" />
                    <XAxis dataKey="hour" tick={tick} axisLine={false} tickLine={false} minTickGap={30} />
                    <YAxis yAxisId="power" width={48} tick={tick} axisLine={false} tickLine={false} unit=" W" />
                    <YAxis yAxisId="irradiance" orientation="right" width={75} tick={tick} axisLine={false} tickLine={false} unit=" W/m²" />
                    <Tooltip contentStyle={tooltip} />
                    <Line yAxisId="power" dataKey="hybrid" name="Hybrid power" unit=" W" stroke="var(--hybrid)" dot={false} strokeWidth={2} isAnimationActive={false} />
                    <Line yAxisId="irradiance" dataKey="irradiance" name="Irradiance" unit=" W/m²" stroke="var(--xgboost)" strokeDasharray="5 4" dot={false} strokeWidth={2} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              </>
            ) : <p className="inline-empty">Generate a forecast to display the comparison.</p>}
          </section>
        </div>

        <section id="performance" className="panel">
          <h2>Model performance</h2>
          <p className="section-note">Test-set accuracy reported by the forecasting API.</p>
          <table className="metrics">
            <thead><tr><th scope="col">Model</th><th scope="col">MAE</th><th scope="col">RMSE</th><th scope="col">R²</th></tr></thead>
            <tbody>
              {MODELS.map(({ key, name, color }) => (
                <tr key={key}>
                  <th scope="row"><i style={{ background: color }} />{name}</th>
                  <td>{performanceMetrics?.[key].mae.toFixed(3) ?? "—"}</td>
                  <td>{performanceMetrics?.[key].rmse.toFixed(3) ?? "—"}</td>
                  <td>{performanceMetrics?.[key].r2.toFixed(3) ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </main>
    </div>
  );
}

export default App;
