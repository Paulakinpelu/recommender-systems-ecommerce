// Recommender Systems for E-commerce — Paul Akinpelu
// Content-based (TF-IDF cosine) + user-based collaborative filtering (cosine), hybrid blend.
(function (global) {
  "use strict";

  var PRODUCTS = [
    {id:"p01",name:"Wireless Noise-Cancelling Headphones",category:"Audio",brand:"SoundCore",price:129,tags:["wireless","bluetooth","noise cancelling","music","travel"],rating:4.6},
    {id:"p02",name:"Bluetooth Portable Speaker",category:"Audio",brand:"SoundCore",price:59,tags:["wireless","bluetooth","speaker","party","music"],rating:4.4},
    {id:"p03",name:"Wired Studio Headphones",category:"Audio",brand:"AudioPro",price:199,tags:["wired","studio","music","professional","headphones"],rating:4.7},
    {id:"p04",name:"Smart Watch Series 5",category:"Wearables",brand:"FitTech",price:249,tags:["fitness","health","smart","running","heart rate"],rating:4.5},
    {id:"p05",name:"Fitness Tracker Band",category:"Wearables",brand:"FitTech",price:49,tags:["fitness","health","steps","sleep","budget"],rating:4.2},
    {id:"p06",name:"Running Shoes AirFlex",category:"Footwear",brand:"RunFast",price:119,tags:["running","sport","fitness","lightweight","shoes"],rating:4.6},
    {id:"p07",name:"Trail Hiking Boots",category:"Footwear",brand:"TrailMax",price:149,tags:["hiking","outdoor","waterproof","boots","travel"],rating:4.5},
    {id:"p08",name:"Mechanical Gaming Keyboard",category:"Computing",brand:"KeyWorks",price:109,tags:["gaming","keyboard","rgb","computer","typing"],rating:4.7},
    {id:"p09",name:"Wireless Ergonomic Mouse",category:"Computing",brand:"KeyWorks",price:45,tags:["wireless","mouse","ergonomic","computer","office"],rating:4.3},
    {id:"p10",name:"4K Monitor 27 inch",category:"Computing",brand:"ViewPlus",price:329,tags:["monitor","4k","computer","office","display"],rating:4.6},
    {id:"p11",name:"Laptop Stand Aluminium",category:"Computing",brand:"ViewPlus",price:39,tags:["laptop","office","ergonomic","desk","aluminium"],rating:4.4},
    {id:"p12",name:"Smartphone Galaxy X",category:"Phones",brand:"Nova",price:799,tags:["smartphone","camera","5g","android","mobile"],rating:4.6},
    {id:"p13",name:"Phone Case Shockproof",category:"Phones",brand:"Nova",price:25,tags:["phone","case","protection","mobile","budget"],rating:4.1},
    {id:"p14",name:"Wireless Charging Pad",category:"Phones",brand:"ChargeIt",price:35,tags:["wireless","charging","phone","desk","fast"],rating:4.3},
    {id:"p15",name:"Electric Kettle 1.7L",category:"Home",brand:"HomePlus",price:42,tags:["kitchen","kettle","home","tea","fast boil"],rating:4.4},
    {id:"p16",name:"Air Fryer XL",category:"Home",brand:"HomePlus",price:119,tags:["kitchen","cooking","healthy","home","air fryer"],rating:4.7},
    {id:"p17",name:"Robot Vacuum Cleaner",category:"Home",brand:"CleanBot",price:299,tags:["smart","home","cleaning","robot","vacuum"],rating:4.5},
    {id:"p18",name:"Yoga Mat Premium",category:"Fitness",brand:"FlexFit",price:35,tags:["yoga","fitness","exercise","mat","health"],rating:4.5},
    {id:"p19",name:"Adjustable Dumbbell Set",category:"Fitness",brand:"FlexFit",price:179,tags:["weights","fitness","strength","exercise","home gym"],rating:4.6},
    {id:"p20",name:"Camping Tent 4-Person",category:"Outdoor",brand:"TrailMax",price:189,tags:["camping","outdoor","tent","travel","waterproof"],rating:4.4},
    {id:"p21",name:"Insulated Water Bottle",category:"Outdoor",brand:"TrailMax",price:22,tags:["bottle","outdoor","running","travel","budget"],rating:4.3},
    {id:"p22",name:"Board Game Strategy Night",category:"Games",brand:"PlayBox",price:45,tags:["board game","family","strategy","party","games"],rating:4.8},
    {id:"p23",name:"Wireless Gaming Controller",category:"Games",brand:"PlayBox",price:65,tags:["gaming","wireless","controller","games","console"],rating:4.6},
    {id:"p24",name:"E-Reader Paperwhite",category:"Reading",brand:"ReadWell",price:139,tags:["reading","books","ebook","travel","lightweight"],rating:4.7}
  ];

  // Sample shoppers and their ratings (1-5). Used for collaborative filtering.
  var USERS = {
    "Amara (music & travel)": {p01:5,p02:4,p24:5,p21:4,p07:3,p12:4},
    "Ben (gamer)": {p08:5,p23:5,p10:4,p01:4,p22:3,p09:3},
    "Chloe (fitness)": {p04:5,p06:5,p18:4,p05:4,p19:4,p21:5},
    "David (home & office)": {p16:5,p17:4,p10:5,p11:4,p15:4,p09:4},
    "Elena (outdoors)": {p07:5,p20:5,p21:5,p06:4,p01:3,p24:4},
    "Frank (budget tech)": {p05:4,p13:4,p14:4,p02:5,p09:4,p21:3}
  };

  function tokens(p){ return (p.category+" "+p.brand+" "+p.tags.join(" ")).toLowerCase().split(/[^a-z0-9]+/).filter(Boolean); }

  function buildTfidf(products){
    var df={}, docs=products.map(tokens);
    docs.forEach(function(d){ Array.from(new Set(d)).forEach(function(t){ df[t]=(df[t]||0)+1; }); });
    var N=products.length, vectors={};
    products.forEach(function(p,i){
      var tf={}, v={};
      docs[i].forEach(function(t){ tf[t]=(tf[t]||0)+1; });
      Object.keys(tf).forEach(function(t){ v[t]=(tf[t]/docs[i].length)*Math.log((N+1)/((df[t]||0)+1))+0; v[t]= (tf[t]/docs[i].length)*(Math.log((N+1)/((df[t]||0)+1))+1); });
      vectors[p.id]=v;
    });
    return vectors;
  }
  function cosine(a,b){
    var dot=0,na=0,nb=0;
    Object.keys(a).forEach(function(k){ na+=a[k]*a[k]; if(b[k]) dot+=a[k]*b[k]; });
    Object.keys(b).forEach(function(k){ nb+=b[k]*b[k]; });
    if(!na||!nb) return 0;
    return dot/(Math.sqrt(na)*Math.sqrt(nb));
  }
  // Content-based: profile = rating-weighted average of liked item vectors
  function contentScores(products, myRatings){
    var vectors=buildTfidf(products), profile={}, total=0;
    Object.keys(myRatings).forEach(function(id){
      var w=myRatings[id]-3; // centre: like >3 positive, dislike negative
      if(!vectors[id]) return;
      total+=Math.abs(w);
      Object.keys(vectors[id]).forEach(function(t){ profile[t]=(profile[t]||0)+w*vectors[id][t]; });
    });
    var scores={};
    products.forEach(function(p){ scores[p.id]= total? cosine(profile, vectors[p.id]) : 0; });
    return scores;
  }
  function userSimilarity(a,b){
    var common=Object.keys(a).filter(function(id){ return b[id]!=null; });
    if(common.length<2) return 0;
    var va={},vb={}; common.forEach(function(id){ va[id]=a[id]; vb[id]=b[id]; });
    return cosine(va,vb);
  }
  // Collaborative: similarity-weighted predicted rating, normalised 0..1
  function collaborativeScores(products, myRatings, users){
    var sims={};
    Object.keys(users).forEach(function(u){ sims[u]=userSimilarity(myRatings, users[u]); });
    var scores={}, neighbours={};
    products.forEach(function(p){
      var num=0, den=0, who=[];
      Object.keys(users).forEach(function(u){
        if(users[u][p.id]!=null && sims[u]>0){ num+=sims[u]*users[u][p.id]; den+=sims[u]; who.push(u); }
      });
      scores[p.id]= den? (num/den)/5 : 0;
      neighbours[p.id]=who;
    });
    return {scores:scores, sims:sims, neighbours:neighbours};
  }
  function recommend(products, myRatings, users, alpha){
    if(alpha==null) alpha=0.5;
    var c=contentScores(products,myRatings), col=collaborativeScores(products,myRatings,users);
    // normalise content scores to 0..1 for blending
    var vals=Object.values(c), max=Math.max.apply(null,vals.concat([0.0001])), min=Math.min.apply(null,vals.concat([0]));
    var out=products.filter(function(p){ return myRatings[p.id]==null; }).map(function(p){
      var cn=(c[p.id]-min)/((max-min)||1);
      var hybrid=alpha*cn+(1-alpha)*col.scores[p.id];
      var shared=p.tags.filter(function(t){
        return Object.keys(myRatings).some(function(id){
          var liked=products.find(function(x){return x.id===id;});
          return myRatings[id]>=4 && liked && liked.tags.indexOf(t)>=0;
        });
      });
      return {product:p, content:cn, collaborative:col.scores[p.id], hybrid:hybrid,
        neighbours:col.neighbours[p.id],
        explanation: explain(p, cn, col.scores[p.id], shared, col.neighbours[p.id])};
    }).sort(function(a,b){ return b.hybrid-a.hybrid; });
    return {recommendations:out, sims:col.sims};
  }
  function explain(p, cn, cf, shared, neighbours){
    var parts=[];
    if(shared.length) parts.push("shares "+shared.slice(0,3).join(", ")+" with items you rated highly");
    if(cn>0.6) parts.push("strong content match to your taste profile");
    else if(cn>0.3) parts.push("moderate content match");
    if(neighbours && neighbours.length) parts.push("rated by similar shoppers: "+neighbours.slice(0,2).join(", "));
    if(cf>0.8) parts.push("predicted rating above 4/5 from neighbours");
    if(!parts.length) parts.push("popular in "+p.category+" (cold-start fallback)");
    return "Recommended because it "+parts.join("; ")+".";
  }

  var api={PRODUCTS:PRODUCTS,USERS:USERS,buildTfidf:buildTfidf,cosine:cosine,contentScores:contentScores,
    userSimilarity:userSimilarity,collaborativeScores:collaborativeScores,recommend:recommend};
  if(typeof module!=="undefined" && module.exports) module.exports=api;
  global.Recommender=api;
})(typeof window!=="undefined"?window:globalThis);
