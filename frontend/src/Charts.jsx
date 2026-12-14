import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

export function PerformanceChart({ rows }) {
  const data = rows.map(row => ({
    name: row.model.replace('Multinomial ', '').replace(' Classifier', ''),
    Accuracy: row.accuracy * 100,
    F1: row.f1 * 100,
  }))
  return <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 12, right: 8, left: -19, bottom: 4 }}>
    <CartesianGrid strokeDasharray="3 5" stroke="#1c2d40" vertical={false}/>
    <XAxis dataKey="name" tick={{ fill: '#8392a6', fontSize: 10 }} axisLine={false} tickLine={false}/>
    <YAxis domain={[0, 100]} tick={{ fill: '#718198', fontSize: 10 }} axisLine={false} tickLine={false}/>
    <Tooltip contentStyle={{ background: '#111d2c', border: '1px solid #263a50', borderRadius: 9, color: '#edf4fc' }} formatter={value => `${value.toFixed(1)}%`}/>
    <Legend wrapperStyle={{ fontSize: 11, color: '#94a4b7' }}/>
    <Bar dataKey="Accuracy" fill="#4285f4" radius={[4, 4, 0, 0]}/>
    <Bar dataKey="F1" fill="#36d6c2" radius={[4, 4, 0, 0]}/>
  </BarChart></ResponsiveContainer></div>
}

export function RocCurve({ rows }) {
  const series = rows.filter(row => row.roc_curve?.length)
  const colors = ['#55a2ff', '#42d5c0', '#b08cff', '#f3b65f', '#f27d91']
  const points = Array.from({ length: 101 }, (_, index) => {
    const fpr = index / 100
    const point = { fpr }
    for (const row of series) {
      const curve = row.roc_curve
      let right = curve.findIndex(value => value.fpr >= fpr)
      if (right < 0) right = curve.length - 1
      const left = Math.max(0, right - 1)
      const a = curve[left], b = curve[right]
      const ratio = b.fpr === a.fpr ? 0 : (fpr - a.fpr) / (b.fpr - a.fpr)
      point[row.model] = a.tpr + Math.max(0, Math.min(1, ratio)) * (b.tpr - a.tpr)
    }
    return point
  })
  return <div className="chart-wrap roc-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={points} margin={{ top: 12, right: 18, left: -15, bottom: 4 }}>
    <CartesianGrid strokeDasharray="3 5" stroke="#1c2d40"/>
    <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fill: '#8392a6', fontSize: 10 }} axisLine={false} tickLine={false} tickFormatter={value => value.toFixed(1)} label={{ value: 'False positive rate', position: 'insideBottom', offset: -1, fill: '#8191a5', fontSize: 9 }}/>
    <YAxis type="number" domain={[0, 1]} tick={{ fill: '#718198', fontSize: 10 }} axisLine={false} tickLine={false} tickFormatter={value => value.toFixed(1)} label={{ value: 'True positive rate', angle: -90, position: 'insideLeft', fill: '#8191a5', fontSize: 9 }}/>
    <Tooltip contentStyle={{ background: '#111d2c', border: '1px solid #263a50', borderRadius: 9, color: '#edf4fc' }} labelFormatter={value => `FPR ${Number(value).toFixed(2)}`} formatter={value => Number(value).toFixed(3)}/>
    <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#718198" strokeDasharray="4 5"/>
    {series.map((row, index) => <Line key={row.model} type="monotone" dataKey={row.model} name={`${row.model} (AUC ${(row.roc_auc ?? 0).toFixed(3)})`} stroke={colors[index % colors.length]} strokeWidth={2} dot={false} isAnimationActive={false}/>) }
    <Legend wrapperStyle={{ fontSize: 10, color: '#94a4b7' }}/>
  </LineChart></ResponsiveContainer></div>
}

