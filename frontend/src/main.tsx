import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ProjectFlow } from './DashboardSetup'
import { LiveMonitor } from './LiveMonitor'
import { OfflineReview, type OfflineMode } from './OfflineReview'
import './styles.css'

type Tab = 'live' | OfflineMode
const tabNames: Record<Tab, string> = { live: 'Live monitor', photo: 'Photo review', video: 'Recording review' }
function App() {
  const [tab, setTab] = useState<Tab>('live')
  const [jobs, setJobs] = useState<Partial<Record<OfflineMode, string>>>({})
  return <>
    <header className="topbar">
      <div className="brand"><span className="brand-mark" aria-hidden="true"><i /></span> Wildlife Watch Zone</div>
      <nav aria-label="Dashboard sections">
        {(Object.entries(tabNames) as Array<[Tab, string]>).map(([key, title]) => <button key={key} type="button"
          aria-current={tab === key ? 'page' : undefined} onClick={() => setTab(key)}>{title}</button>)}
      </nav>
    </header>
    <main>
      <div className="heading"><h1>{tabNames[tab]}</h1>
        <p>{tab === 'live' ? 'Monitor a camera and review the evidence for each alert.'
          : tab === 'photo' ? 'Inspect detections, small subjects, and the evidence behind the watch-zone decision.'
            : 'Review sampled video, fence events, and the decision timeline.'}</p></div>
      <ProjectFlow />
      <div hidden={tab !== 'live'}><LiveMonitor /></div>
      {tab !== 'live' && <OfflineReview key={tab} mode={tab} jobId={jobs[tab]}
        setJob={id => setJobs(previous => ({ ...previous, [tab]: id }))} />}
    </main>
  </>
}

const root = document.getElementById('root')
if (root) createRoot(root).render(<App />)
