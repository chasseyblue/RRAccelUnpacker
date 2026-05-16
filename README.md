# RRAccelUnpacker
Ridge Racer Accelerated / Ridge Racer Accelerated HD Unpacker

Python script that decompresses carx.dat archives, and outputs the geometry with UVs as OBJH+MTL.


## Outputs
- Seperated Geometry including all LODs
- Combined Geometry (for debugging)
- manifest CSV `index,name,type_id,rel_offset_hex,chunk_size,payload_size,chunk_flag,format_byte,decoded_as,vertices,normals,uvs,triangles,materials,error`
- textures CSV `index,name,width,height,format_byte,file`
- chunks output during dat parsing

## Supports
- Vehilce Geometry to OBJ+MTL
- World geometry to OBJ+MTL (currently may miss triangles, not perfect)

## Usage

> Adjust for your operating system and environment variables if needed

`python rra_unpacker.py ./car*.dat -o exported_cars --scale 0.001`

## Requirements
- Ridge Racer Accelerated IPA
- Python 3 (Python set in PATH)
- Pillow `pip install pillow`

## Bugs
- Lower LOD textures extract with incorrect colours, may resolve in the future but not priority.
- World geometry has missing triangles, will need to improve world to OBJ code.
