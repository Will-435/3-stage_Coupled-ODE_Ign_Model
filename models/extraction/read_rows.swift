import Foundation
import PDFKit
import Vision
import CoreGraphics
let document=PDFDocument(url:URL(fileURLWithPath:CommandLine.arguments[1]))!
let rowData=try Data(contentsOf:URL(fileURLWithPath:CommandLine.arguments[2]))
let pages=try JSONSerialization.jsonObject(with:rowData) as! [[String:Any]]
let destination=URL(fileURLWithPath:CommandLine.arguments[3])
for spec in pages {
 let n=spec["page"] as! Int;let target=destination.appendingPathComponent(String(format:"page-%03d.json",n))
 if FileManager.default.fileExists(atPath:target.path){continue}
 let page=document.page(at:n-1)!;let rect=page.bounds(for:.mediaBox);let scale:CGFloat=3
 let ctx=CGContext(data:nil,width:Int(rect.width*scale),height:Int(rect.height*scale),bitsPerComponent:8,bytesPerRow:0,space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGImageAlphaInfo.noneSkipLast.rawValue)!
 ctx.setFillColor(CGColor(gray:1,alpha:1));ctx.fill(CGRect(x:0,y:0,width:rect.width*scale,height:rect.height*scale));ctx.scaleBy(x:scale,y:scale);page.draw(with:.mediaBox,to:ctx)
 let whole=ctx.makeImage()!;var records:[[String:Any]]=[]
 for (index,y) in (spec["ys"] as! [Double]).enumerated(){
  let lower=y-0.0085;let upper=y+0.0085
  let crop=whole.cropping(to:CGRect(x:0.14*Double(whole.width),y:(1-upper)*Double(whole.height),width:0.72*Double(whole.width),height:(upper-lower)*Double(whole.height)))!
  let request=VNRecognizeTextRequest();request.recognitionLevel = .accurate;request.usesLanguageCorrection=false;request.recognitionLanguages=["en-US"];request.minimumTextHeight=0.28
  try VNImageRequestHandler(cgImage:crop,options:[:]).perform([request])
  let blocks=(request.results ?? []).compactMap{b -> [String:Any]? in
   guard let c=b.topCandidates(1).first else{return nil}
   return ["text":c.string,"confidence":c.confidence,"x":0.14+b.boundingBox.minX*0.72,"w":b.boundingBox.width*0.72]
  }
  records.append(["candidate":index+1,"y":y,"blocks":blocks])
 }
 try JSONSerialization.data(withJSONObject:records,options:[.prettyPrinted,.sortedKeys]).write(to:target)
 print("PAGE \(n): \(records.count) rows");fflush(stdout)
}
