import React, { useMemo, useRef, useState, useEffect } from 'react'
import axios from 'axios'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as THREE from 'three'

function OBJViewer({ objUrl, mtlUrl }) {
  const group = useRef()
  const [object, setObject] = useState(null)

  useEffect(() => {
    if (!objUrl || !mtlUrl) return
    let cancelled = false
    ;(async () => {
      const [{ MTLLoader }, { OBJLoader }] = await Promise.all([
        import('three/examples/jsm/loaders/MTLLoader.js'),
        import('three/examples/jsm/loaders/OBJLoader.js')
      ])
      const mtlLoader = new MTLLoader()
      mtlLoader.load(mtlUrl, (materials) => {
        materials.preload()
        const objLoader = new OBJLoader()
        objLoader.setMaterials(materials)
        objLoader.load(objUrl, (obj) => {
          if (cancelled) return
          // 중앙 정렬 & 스케일 조정
          const box = new THREE.Box3().setFromObject(obj)
          const size = new THREE.Vector3(); box.getSize(size)
          const center = new THREE.Vector3(); box.getCenter(center)
          obj.position.sub(center)
          const maxSide = Math.max(size.x, size.y, size.z)
          const scale = 2.0 / (maxSide || 1)
          obj.scale.setScalar(scale)
          setObject(obj)
        })
      })
    })()
    return () => { cancelled = true }
  }, [objUrl, mtlUrl])

  useFrame(() => {
    if (group.current && object) {
      group.current.rotation.y += 0.003
    }
  })

  return (
    <group ref={group}>
      {object && <primitive object={object} />}
    </group>
  )
}

export default function App() {
  const [file, setFile] = useState(null)
  const [scale, setScale] = useState(0.8)
  const [downsample, setDownsample] = useState(4)
  const [invert, setInvert] = useState(false)
  const [res, setRes] = useState(null)
  const [loading, setLoading] = useState(false)
  const backend = useMemo(() => (import.meta.env.VITE_BACKEND || 'http://localhost:8000'), [])

  async function onSubmit(e){
    e.preventDefault()
    if(!file) return
    setLoading(true); setRes(null)
    const fd = new FormData()
    fd.append('file', file)
    fd.append('scale', String(scale))
    fd.append('downsample', String(downsample))
    fd.append('invert', String(invert))
    try{
      const { data } = await axios.post(`${backend}/api/convert`, fd, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      setRes(data)
    }catch(err){
      alert(err?.response?.data?.error || err.message)
    }finally{
      setLoading(false)
    }
  }

  return (
    <div className="wrap">
      <h1>3D Visualizer</h1>
      <div className="card" style={{marginBottom:16}}>
        <form onSubmit={onSubmit} className="row">
          <div>
            <label>이미지 업로드</label>
            <input type="file" accept="image/*" onChange={e=>setFile(e.target.files?.[0]||null)} />
          </div>
          <div>
            <label>scale</label>
            <input type="number" step="0.1" value={scale} onChange={e=>setScale(parseFloat(e.target.value)||0.8)} />
          </div>
          <div>
            <label>downsample</label>
            <input type="number" step="1" value={downsample} onChange={e=>setDownsample(parseInt(e.target.value)||4)} />
          </div>
          <div style={{display:'flex', alignItems:'center', gap:8}}>
            <input id="invert" type="checkbox" checked={invert} onChange={e=>setInvert(e.target.checked)} />
            <label htmlFor="invert">invert depth</label>
          </div>
          <div style={{alignSelf:'end'}}>
            <button className="btn" disabled={!file || loading}>{loading? '처리중...' : '변환하기'}</button>
          </div>
        </form>
      </div>

      {res && (
        <div className="row">
          <div className="card" style={{flex: '1 1 360px'}}>
            <h3>Shaded Preview</h3>
            <img src={res.shaded_url} alt="shaded" />
            <p>
              <a href={res.obj_url} target="_blank">OBJ</a> ·{" "}
              <a href={res.mtl_url} target="_blank">MTL</a> ·{" "}
              <a href={res.texture_url} target="_blank">Texture</a> ·{" "}
              <a href={res.ply_url} target="_blank">PLY</a> ·{" "}
              <a href={res.depth_url} target="_blank">Depth</a>
            </p>
          </div>

          <div className="card" style={{flex:'1 1 480px'}}>
            <h3>3D View (OBJ)</h3>
            <Canvas camera={{ position: [0, 0.5, 3] }} style={{ height: 420, background:'#0b1020', borderRadius:12 }}>
              <ambientLight intensity={0.5} />
              <directionalLight position={[2, 2, 2]} intensity={1.2} />
              {res.obj_url && res.mtl_url && <OBJViewer objUrl={res.obj_url} mtlUrl={res.mtl_url} />}
              <OrbitControls enableDamping />
            </Canvas>
          </div>
        </div>
      )}

      {!res && (
        <p style={{opacity:.8}}>이미지를 업로드하고 <b>변환하기</b>를 누르면, 3D 셰이딩 프리뷰와 OBJ/PLY 링크가 생성됩니다.</p>
      )}
    </div>
  )
}
