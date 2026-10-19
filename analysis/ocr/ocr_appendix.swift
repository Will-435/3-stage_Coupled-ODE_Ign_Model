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
 let request=VNRecognizeTextRequest();request.recognitionLevel = .accurate;request.usesLanguageCorrection=false;request.recognitionLanguages=["en-US"]
 try VNImageRequestHandler(cgImage:context.makeImage()!,options:[:]).perform([request])
 let records=(request.results ?? []).compactMap{observation -> [String:Any]? in
  guard let text=observation.topCandidates(1).first else{return nil}
  let b=observation.boundingBox
  return ["text":text.string,"confidence":text.confidence,"x":b.minX,"y":b.minY,"w":b.width,"h":b.height]
 }
 let data=try JSONSerialization.data(withJSONObject:records,options:[.prettyPrinted,.sortedKeys]);try data.write(to:target)
 print("PAGE \(n): \(records.count) blocks");fflush(stdout)
}
