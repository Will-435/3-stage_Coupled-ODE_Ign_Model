import Foundation
import PDFKit
import Vision
import CoreGraphics
let source=URL(fileURLWithPath:CommandLine.arguments[1])
let destination=URL(fileURLWithPath:CommandLine.arguments[2])
let document=PDFDocument(url:source)!
for n in 143...195 {
 let target=destination.appendingPathComponent(String(format:"page-%03d.json",n))
 if FileManager.default.fileExists(atPath:target.path){continue}
 let page=document.page(at:n-1)!
 let rect=page.bounds(for:.mediaBox)
 let scale:CGFloat=3.0
 let context=CGContext(data:nil,width:Int(rect.width*scale),height:Int(rect.height*scale),bitsPerComponent:8,bytesPerRow:0,space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGImageAlphaInfo.noneSkipLast.rawValue)!
 context.setFillColor(CGColor(gray:1,alpha:1));context.fill(CGRect(x:0,y:0,width:rect.width*scale,height:rect.height*scale));context.scaleBy(x:scale,y:scale)
 page.draw(with:.mediaBox,to:context)
 var records:[[String:Any]]=[]
 let whole=context.makeImage()!
 for lower in stride(from:0.065,through:0.815,by:0.075){
  let upper=min(lower+0.09,0.92)
  let crop=whole.cropping(to:CGRect(x:0,y:(1-upper)*Double(whole.height),width:Double(whole.width),height:(upper-lower)*Double(whole.height)))!
  let request=VNRecognizeTextRequest();request.recognitionLevel = .accurate;request.usesLanguageCorrection=false;request.recognitionLanguages=["en-US"]
  try VNImageRequestHandler(cgImage:crop,options:[:]).perform([request])
  for observation in request.results ?? [] {
   guard let text=observation.topCandidates(1).first else{continue}
   let b=observation.boundingBox
   records.append(["text":text.string,"confidence":text.confidence,"x":b.minX,"y":lower+b.minY*(upper-lower),"w":b.width,"h":b.height*(upper-lower)])
  }
 }
 let data=try JSONSerialization.data(withJSONObject:records,options:[.prettyPrinted,.sortedKeys]);try data.write(to:target)
 print("PAGE \(n): \(records.count) blocks");fflush(stdout)
}
