/*
	Copyright (C) 2026 Bryan Little

	This file is part of WWCL.

	WWCL is free software: you can redistribute it and/or modify
	it under the terms of the GNU General Public License as published by
	the Free Software Foundation, either version 3 of the License, or
	(at your option) any later version.

	WWCL is distributed in the hope that it will be useful,
	but WITHOUT ANY WARRANTY; without even the implied warranty of
	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
	GNU General Public License for more details.

	You should have received a copy of the GNU General Public License
	along with WWCL.  If not, see <https://www.gnu.org/licenses/>.
*/

/*
	selftest_known.h - the known special instances for the self test (selftest.h)

	378 known special instances, sorted by p: the type (1 or -1 for a Wieferich
	special instance, the jacobi symbol (2/p); 2 for Wall-Sun-Sun), p and the quotient A, as the
	result file writes them (threshold 1000).
*/

static const selftest_known_instance g_selftest_known[378] = {
	{  2,   265174785950610443ULL,   193 },	// Wall-Sun-Sun
	{  2,   271773541567287811ULL,   353 },	// Wall-Sun-Sun
	{  2,   275918377171619471ULL,  -934 },	// Wall-Sun-Sun
	{  2,   280247919559540157ULL,  -136 },	// Wall-Sun-Sun
	{  2,   288625582525233983ULL,  -581 },	// Wall-Sun-Sun
	{  2,   301994398944246263ULL,   484 },	// Wall-Sun-Sun
	{  2,   311266075195565437ULL,   128 },	// Wall-Sun-Sun
	{  2,   322490593918057139ULL,   875 },	// Wall-Sun-Sun
	{  2,   326169841349030089ULL,   322 },	// Wall-Sun-Sun
	{  2,   327783005635450633ULL,  -483 },	// Wall-Sun-Sun
	{  2,   334141212264608839ULL,   185 },	// Wall-Sun-Sun
	{  2,   335288486366235979ULL,  -424 },	// Wall-Sun-Sun
	{  2,   335673478582831903ULL,  -293 },	// Wall-Sun-Sun
	{  2,   336187401029288659ULL,  -110 },	// Wall-Sun-Sun
	{  2,   336728360539649891ULL,  -863 },	// Wall-Sun-Sun
	{  2,   338772621946054253ULL,    91 },	// Wall-Sun-Sun
	{  2,   339046898020262909ULL,  -674 },	// Wall-Sun-Sun
	{  2,   354674325872487571ULL,  -456 },	// Wall-Sun-Sun
	{  2,   355377039554323483ULL,   952 },	// Wall-Sun-Sun
	{  2,   360608832395941309ULL,   438 },	// Wall-Sun-Sun
	{  2,   367480466382470323ULL,  -160 },	// Wall-Sun-Sun
	{  2,   379707973007591407ULL,   776 },	// Wall-Sun-Sun
	{  2,   390005190704343719ULL,   896 },	// Wall-Sun-Sun
	{  2,   394669464146640107ULL,  -287 },	// Wall-Sun-Sun
	{  2,   402831550709913541ULL,    93 },	// Wall-Sun-Sun
	{  2,   403783167448731731ULL,   -57 },	// Wall-Sun-Sun
	{  2,   405339596185427209ULL,  -880 },	// Wall-Sun-Sun
	{  2,   416797776856723963ULL,  -689 },	// Wall-Sun-Sun
	{  2,   433249266421480219ULL,   206 },	// Wall-Sun-Sun
	{  2,   436104277560443137ULL,  -225 },	// Wall-Sun-Sun
	{  2,   442344705062318243ULL,  -338 },	// Wall-Sun-Sun
	{  2,   451494303496371977ULL,  -915 },	// Wall-Sun-Sun
	{  2,   472974452878122119ULL,   134 },	// Wall-Sun-Sun
	{  2,   491407503845352433ULL,  -666 },	// Wall-Sun-Sun
	{  2,   502448843023728877ULL,  -743 },	// Wall-Sun-Sun
	{  2,   513742826279479981ULL,   766 },	// Wall-Sun-Sun
	{  2,   526672104507570613ULL,    31 },	// Wall-Sun-Sun
	{  2,   530651126109905839ULL,   987 },	// Wall-Sun-Sun
	{  2,   535646070853498511ULL,   843 },	// Wall-Sun-Sun
	{  2,   553722167751262087ULL,  -660 },	// Wall-Sun-Sun
	{  2,   600179508438114439ULL,   194 },	// Wall-Sun-Sun
	{  2,   600290974592050163ULL,   415 },	// Wall-Sun-Sun
	{ -1,   609757445465783651ULL,   346 },	// Wieferich (-1)
	{  1,   627897294416289889ULL,   762 },	// Wieferich (+1)
	{  2,   635273758430393077ULL,   217 },	// Wall-Sun-Sun
	{  1,   643890507823060153ULL,  -144 },	// Wieferich (+1)
	{  2,   644641976298227449ULL,   344 },	// Wall-Sun-Sun
	{  1,   650201683667549087ULL,   704 },	// Wieferich (+1)
	{ -1,   658644347882739677ULL,   321 },	// Wieferich (-1)
	{  2,   668862350801890387ULL,   806 },	// Wall-Sun-Sun
	{  2,   676018199502001249ULL,  -478 },	// Wall-Sun-Sun
	{  2,   677911084333577201ULL,  -266 },	// Wall-Sun-Sun
	{  2,   679673452464335059ULL,  -652 },	// Wall-Sun-Sun
	{ -1,   686117065464857843ULL,  -868 },	// Wieferich (-1)
	{ -1,   687016316091069379ULL,    43 },	// Wieferich (-1)
	{  2,   692817614195741471ULL,  -866 },	// Wall-Sun-Sun
	{  2,   699248412563579699ULL,  -603 },	// Wall-Sun-Sun
	{  2,   724564293982148827ULL,  -745 },	// Wall-Sun-Sun
	{  2,   752447261754555893ULL,  -221 },	// Wall-Sun-Sun
	{ -1,   752815215240271541ULL,   978 },	// Wieferich (-1)
	{  2,   766195652202651859ULL,   729 },	// Wall-Sun-Sun
	{  2,   769220322018207847ULL,   -63 },	// Wall-Sun-Sun
	{ -1,   771071235198349117ULL,   175 },	// Wieferich (-1)
	{  1,   785743138638825559ULL,  -649 },	// Wieferich (+1)
	{  2,   808068744107201503ULL,   796 },	// Wall-Sun-Sun
	{  1,   827009406627879953ULL,   435 },	// Wieferich (+1)
	{  2,   834192311345403193ULL,  -491 },	// Wall-Sun-Sun
	{ -1,   840874129244632141ULL,   341 },	// Wieferich (-1)
	{  1,   855598010681071607ULL,   465 },	// Wieferich (+1)
	{  2,   866570247696710281ULL,  -900 },	// Wall-Sun-Sun
	{  1,   876790909851490633ULL,   -66 },	// Wieferich (+1)
	{  1,   895492983238507337ULL,   613 },	// Wieferich (+1)
	{  2,   906491513294176669ULL,  -325 },	// Wall-Sun-Sun
	{  2,   909606907578584101ULL,  -657 },	// Wall-Sun-Sun
	{  1,   914889264377425951ULL,  -278 },	// Wieferich (+1)
	{  2,   918554177918369827ULL,   846 },	// Wall-Sun-Sun
	{  2,   922528969401212687ULL,  -538 },	// Wall-Sun-Sun
	{ -1,   940281055637098403ULL,    26 },	// Wieferich (-1)
	{ -1,   941494867522123147ULL,   619 },	// Wieferich (-1)
	{ -1,   941570197709951917ULL,   102 },	// Wieferich (-1)
	{  2,   943960032733450633ULL,   -74 },	// Wall-Sun-Sun
	{  2,   993647682228182543ULL,   514 },	// Wall-Sun-Sun
	{ -1,   994133457887982043ULL,   104 },	// Wieferich (-1)
	{  2,  1008346925490846749ULL,  -860 },	// Wall-Sun-Sun
	{  1,  1013354801574072679ULL,   375 },	// Wieferich (+1)
	{  1,  1032302381414077441ULL,   984 },	// Wieferich (+1)
	{  2,  1036010675896998101ULL,  -821 },	// Wall-Sun-Sun
	{  2,  1041655516372419433ULL,   781 },	// Wall-Sun-Sun
	{  2,  1065538862646429313ULL,   759 },	// Wall-Sun-Sun
	{ -1,  1078957596807087163ULL,   599 },	// Wieferich (-1)
	{ -1,  1083763039310540021ULL,   691 },	// Wieferich (-1)
	{ -1,  1085709022580503021ULL,  -780 },	// Wieferich (-1)
	{ -1,  1116721316494841131ULL,   111 },	// Wieferich (-1)
	{  1,  1126184229062119639ULL,  -373 },	// Wieferich (+1)
	{  2,  1138639654684539001ULL,  -699 },	// Wall-Sun-Sun
	{  2,  1139147924346142019ULL,   839 },	// Wall-Sun-Sun
	{  2,  1154115624658501777ULL,  -862 },	// Wall-Sun-Sun
	{ -1,  1157151969849203971ULL,  -943 },	// Wieferich (-1)
	{  2,  1159647357342679739ULL,   334 },	// Wall-Sun-Sun
	{ -1,  1160060293371886661ULL,  -102 },	// Wieferich (-1)
	{ -1,  1161818446125265459ULL,  -345 },	// Wieferich (-1)
	{ -1,  1175093030144873293ULL,   206 },	// Wieferich (-1)
	{  2,  1220799169565618273ULL,   -22 },	// Wall-Sun-Sun
	{  2,  1220832087568390567ULL,  -137 },	// Wall-Sun-Sun
	{ -1,  1230727012902908837ULL,  -134 },	// Wieferich (-1)
	{ -1,  1232008005026940797ULL,  -351 },	// Wieferich (-1)
	{  2,  1258835178277797433ULL,   365 },	// Wall-Sun-Sun
	{  2,  1265167994382884233ULL,  -404 },	// Wall-Sun-Sun
	{  2,  1272054496083055469ULL,  -863 },	// Wall-Sun-Sun
	{ -1,  1273101458124887507ULL,  -579 },	// Wieferich (-1)
	{  1,  1274174785583172377ULL,   363 },	// Wieferich (+1)
	{ -1,  1291128997345749011ULL,   508 },	// Wieferich (-1)
	{  2,  1310309148158577857ULL,   163 },	// Wall-Sun-Sun
	{  1,  1312770908774705111ULL,   420 },	// Wieferich (+1)
	{ -1,  1313954202711275987ULL,  -484 },	// Wieferich (-1)
	{ -1,  1314815137551247547ULL,  -947 },	// Wieferich (-1)
	{ -1,  1319723212922400371ULL,   980 },	// Wieferich (-1)
	{  2,  1319778949106485831ULL,   737 },	// Wall-Sun-Sun
	{  1,  1344508826781361721ULL,   512 },	// Wieferich (+1)
	{  2,  1350879641559167999ULL,  -287 },	// Wall-Sun-Sun
	{  2,  1389918121856118923ULL,  -183 },	// Wall-Sun-Sun
	{  2,  1412404087334554547ULL,  -921 },	// Wall-Sun-Sun
	{  2,  1439672842437422689ULL,  -487 },	// Wall-Sun-Sun
	{ -1,  1453011679588386293ULL,   -70 },	// Wieferich (-1)
	{  2,  1470797826739086253ULL,  -834 },	// Wall-Sun-Sun
	{  2,  1488801252115655089ULL,   461 },	// Wall-Sun-Sun
	{ -1,  1506273603412323899ULL,  -660 },	// Wieferich (-1)
	{  2,  1510412753764289581ULL,   177 },	// Wall-Sun-Sun
	{ -1,  1518732840848525837ULL,    41 },	// Wieferich (-1)
	{  2,  1525158183117022591ULL,   -54 },	// Wall-Sun-Sun
	{  2,  1569497989872531127ULL,   499 },	// Wall-Sun-Sun
	{  2,  1574146664129693299ULL,   294 },	// Wall-Sun-Sun
	{ -1,  1579453872871881451ULL,  -553 },	// Wieferich (-1)
	{  2,  1587566279396176337ULL,   360 },	// Wall-Sun-Sun
	{  1,  1611225585129810233ULL,   -89 },	// Wieferich (+1)
	{  2,  1644351449359267339ULL,  -906 },	// Wall-Sun-Sun
	{  1,  1645081422432752399ULL,  -545 },	// Wieferich (+1)
	{  2,  1657098625216880189ULL,   191 },	// Wall-Sun-Sun
	{  1,  1711656073147347559ULL,  -956 },	// Wieferich (+1)
	{  1,  1713380095653669769ULL,    40 },	// Wieferich (+1)
	{  1,  1713650768018997361ULL,  -621 },	// Wieferich (+1)
	{  2,  1726017311080242571ULL,  -714 },	// Wall-Sun-Sun
	{  2,  1727602104758278141ULL,  -871 },	// Wall-Sun-Sun
	{  2,  1737266549632911587ULL,   887 },	// Wall-Sun-Sun
	{ -1,  1766204672492518387ULL,    66 },	// Wieferich (-1)
	{  2,  1783517285768320159ULL,  -778 },	// Wall-Sun-Sun
	{  2,  1801709904999372713ULL,  -659 },	// Wall-Sun-Sun
	{  2,  1804878006930374359ULL,   803 },	// Wall-Sun-Sun
	{  2,  1808879575986135049ULL,   -99 },	// Wall-Sun-Sun
	{  2,  1814951200821498811ULL,  -943 },	// Wall-Sun-Sun
	{  2,  1820521118213422367ULL,  -606 },	// Wall-Sun-Sun
	{  2,  1848906432719630173ULL,   -50 },	// Wall-Sun-Sun
	{  2,  1864230939457561373ULL,   117 },	// Wall-Sun-Sun
	{  1,  1877365885595766719ULL,   246 },	// Wieferich (+1)
	{  2,  1892305137588461251ULL,  -585 },	// Wall-Sun-Sun
	{  2,  1934602398599649371ULL,  -335 },	// Wall-Sun-Sun
	{  2,  1946598970925076683ULL,   770 },	// Wall-Sun-Sun
	{ -1,  1965700223942938451ULL,  -723 },	// Wieferich (-1)
	{  1,  1977982980595247903ULL,  -528 },	// Wieferich (+1)
	{  1,  1985323497476436361ULL,  -643 },	// Wieferich (+1)
	{ -1,  2045679646455910891ULL,   411 },	// Wieferich (-1)
	{  1,  2045794068258766673ULL,   291 },	// Wieferich (+1)
	{  1,  2058279952212496447ULL,   243 },	// Wieferich (+1)
	{ -1,  2063151826532349757ULL,  -925 },	// Wieferich (-1)
	{ -1,  2085167632964876651ULL,  -280 },	// Wieferich (-1)
	{  2,  2111527238803764823ULL,  1000 },	// Wall-Sun-Sun
	{  1,  2112211835641813751ULL,  -683 },	// Wieferich (+1)
	{  2,  2117873850825558367ULL,  -711 },	// Wall-Sun-Sun
	{ -1,  2174860071879995459ULL,  -970 },	// Wieferich (-1)
	{  2,  2175670123103080333ULL,  -683 },	// Wall-Sun-Sun
	{ -1,  2181064407498451669ULL,   997 },	// Wieferich (-1)
	{ -1,  2203691896030340357ULL,  -358 },	// Wieferich (-1)
	{  2,  2278944550711744301ULL,   473 },	// Wall-Sun-Sun
	{  1,  2313909494548491601ULL,   695 },	// Wieferich (+1)
	{ -1,  2337768704060593093ULL,   692 },	// Wieferich (-1)
	{  2,  2366680684619913713ULL,   -55 },	// Wall-Sun-Sun
	{  1,  2383000072549440017ULL,   491 },	// Wieferich (+1)
	{  1,  2452837131622151903ULL,  -999 },	// Wieferich (+1)
	{  1,  2494295612228088593ULL,  -695 },	// Wieferich (+1)
	{  2,  2569278229005192557ULL,    12 },	// Wall-Sun-Sun
	{ -1,  2582998306760104787ULL,  -853 },	// Wieferich (-1)
	{  1,  2603809432654826951ULL,  -351 },	// Wieferich (+1)
	{ -1,  2612137474281944333ULL,   435 },	// Wieferich (-1)
	{  2,  2636966606170662281ULL,  -103 },	// Wall-Sun-Sun
	{  1,  2703722723061334727ULL,  -652 },	// Wieferich (+1)
	{  2,  2711906047097379149ULL,  -337 },	// Wall-Sun-Sun
	{  2,  2768953411280598541ULL,   611 },	// Wall-Sun-Sun
	{ -1,  2772200112365392939ULL,   146 },	// Wieferich (-1)
	{ -1,  2777541295333889251ULL,   198 },	// Wieferich (-1)
	{  2,  2826524683690922587ULL,   630 },	// Wall-Sun-Sun
	{  2,  2864658549724231801ULL,   789 },	// Wall-Sun-Sun
	{  1,  2886787440056310223ULL,  -925 },	// Wieferich (+1)
	{  2,  2927311866730249133ULL,  -975 },	// Wall-Sun-Sun
	{  2,  2935150216868004197ULL,   554 },	// Wall-Sun-Sun
	{ -1,  2987906599824567347ULL,  -633 },	// Wieferich (-1)
	{  2,  3013847511768498869ULL,  -694 },	// Wall-Sun-Sun
	{  1,  3026007365439738319ULL,  -127 },	// Wieferich (+1)
	{  2,  3071294187877470251ULL,    14 },	// Wall-Sun-Sun
	{  2,  3078436783556862919ULL,    96 },	// Wall-Sun-Sun
	{  2,  3112537565132193091ULL,   -47 },	// Wall-Sun-Sun
	{  2,  3113297453034997001ULL,   600 },	// Wall-Sun-Sun
	{  1,  3156824277937156367ULL,     7 },	// Wieferich (+1)
	{ -1,  3262987712888285677ULL,   974 },	// Wieferich (-1)
	{ -1,  3310822395859387499ULL,   889 },	// Wieferich (-1)
	{  1,  3364833340455561703ULL,  -519 },	// Wieferich (+1)
	{ -1,  3402642758475672347ULL,  -854 },	// Wieferich (-1)
	{  1,  3548810100329819609ULL,   369 },	// Wieferich (+1)
	{  2,  3556834815976311161ULL,   442 },	// Wall-Sun-Sun
	{  2,  3581407490439223073ULL,    44 },	// Wall-Sun-Sun
	{  2,  3587667803148196991ULL,   774 },	// Wall-Sun-Sun
	{  2,  3599677279613820941ULL,  -935 },	// Wall-Sun-Sun
	{  1,  3620111282180444977ULL,   400 },	// Wieferich (+1)
	{  2,  3624662602513738727ULL,   527 },	// Wall-Sun-Sun
	{  1,  3650616153448916231ULL,  -613 },	// Wieferich (+1)
	{  2,  3664522484634852851ULL,  -539 },	// Wall-Sun-Sun
	{ -1,  3727438855454895059ULL,   299 },	// Wieferich (-1)
	{  2,  3768732338316512561ULL,   845 },	// Wall-Sun-Sun
	{  2,  3780945182128868839ULL,  -101 },	// Wall-Sun-Sun
	{  2,  3968871825729107639ULL,   370 },	// Wall-Sun-Sun
	{  2,  3970941363117893093ULL,  -578 },	// Wall-Sun-Sun
	{  2,  4024773272052245441ULL,   350 },	// Wall-Sun-Sun
	{  1,  4224151286544190943ULL,   -48 },	// Wieferich (+1)
	{ -1,  4244411420517068077ULL,  -938 },	// Wieferich (-1)
	{  1,  4259958068218022449ULL,  -837 },	// Wieferich (+1)
	{  2,  4307122318697712889ULL,  -676 },	// Wall-Sun-Sun
	{  2,  4347494162360787731ULL,  -119 },	// Wall-Sun-Sun
	{ -1,  4351637948174922011ULL,   812 },	// Wieferich (-1)
	{ -1,  4392621513613709083ULL,   399 },	// Wieferich (-1)
	{  1,  4422123467982117871ULL,  -605 },	// Wieferich (+1)
	{  2,  4451949312000080921ULL,  -245 },	// Wall-Sun-Sun
	{  2,  4467832469503794091ULL,   136 },	// Wall-Sun-Sun
	{  1,  4501103534284536593ULL,   928 },	// Wieferich (+1)
	{  2,  4547926073102261489ULL,    73 },	// Wall-Sun-Sun
	{  1,  4563840980578911217ULL,   143 },	// Wieferich (+1)
	{  1,  4723097908557641231ULL,   -22 },	// Wieferich (+1)
	{  1,  4772967128780900993ULL,   755 },	// Wieferich (+1)
	{ -1,  4816540173521408069ULL,   -25 },	// Wieferich (-1)
	{  2,  4819210287789517931ULL,   454 },	// Wall-Sun-Sun
	{  1,  4853303070637809751ULL,  -358 },	// Wieferich (+1)
	{ -1,  4859914636917552677ULL,   974 },	// Wieferich (-1)
	{  2,  4863126193146317651ULL,   390 },	// Wall-Sun-Sun
	{  2,  5019871074793477759ULL,   861 },	// Wall-Sun-Sun
	{ -1,  5130600379029183251ULL,  -240 },	// Wieferich (-1)
	{  2,  5262705844026957617ULL,   424 },	// Wall-Sun-Sun
	{  2,  5293098528579555587ULL,   396 },	// Wall-Sun-Sun
	{  2,  5315474977327076143ULL,  -279 },	// Wall-Sun-Sun
	{ -1,  5351055761577636389ULL,   -33 },	// Wieferich (-1)
	{  2,  5366732580902598967ULL,   975 },	// Wall-Sun-Sun
	{  2,  5482639545136274177ULL,   262 },	// Wall-Sun-Sun
	{ -1,  5499402689062056419ULL,  -959 },	// Wieferich (-1)
	{ -1,  5692532581145798909ULL,  -201 },	// Wieferich (-1)
	{  1,  5764923163084013353ULL,  -465 },	// Wieferich (+1)
	{  1,  5814301776793357817ULL,   694 },	// Wieferich (+1)
	{  2,  5815989823842993593ULL,   793 },	// Wall-Sun-Sun
	{  2,  5821064238440681911ULL,  -169 },	// Wall-Sun-Sun
	{  1,  5870942788538325623ULL,   150 },	// Wieferich (+1)
	{ -1,  6037629838258934269ULL,   353 },	// Wieferich (-1)
	{ -1,  6039028458719575747ULL,  -959 },	// Wieferich (-1)
	{  1,  6117602670169893313ULL,   492 },	// Wieferich (+1)
	{  1,  6142647479466830719ULL,  -786 },	// Wieferich (+1)
	{  2,  6213404916570797731ULL,   299 },	// Wall-Sun-Sun
	{  2,  6284455801107766253ULL,  -729 },	// Wall-Sun-Sun
	{  1,  6337459626978372847ULL,   567 },	// Wieferich (+1)
	{  2,  6338633414632776787ULL,   651 },	// Wall-Sun-Sun
	{ -1,  6359253338980769323ULL,  -708 },	// Wieferich (-1)
	{  2,  6426072133874103467ULL,   293 },	// Wall-Sun-Sun
	{  2,  6462545295877881697ULL,  -240 },	// Wall-Sun-Sun
	{  2,  6780200570851955609ULL,   507 },	// Wall-Sun-Sun
	{  1,  6889416182020052567ULL,   382 },	// Wieferich (+1)
	{  2,  7037212337064592271ULL,  -958 },	// Wall-Sun-Sun
	{ -1,  7171018375812873403ULL,  -795 },	// Wieferich (-1)
	{ -1,  7240739434286278621ULL,  -462 },	// Wieferich (-1)
	{  2,  7332567996717841289ULL,   304 },	// Wall-Sun-Sun
	{  2,  7503326842400582729ULL,  -131 },	// Wall-Sun-Sun
	{  2,  7569877944325503977ULL,  -785 },	// Wall-Sun-Sun
	{  1,  7611134655440224991ULL,   595 },	// Wieferich (+1)
	{  2,  7657815373134821129ULL,   405 },	// Wall-Sun-Sun
	{  2,  7665762181374748069ULL,    -1 },	// Wall-Sun-Sun
	{ -1,  7700055952507980829ULL,  -463 },	// Wieferich (-1)
	{  2,  7832959705878420541ULL,  -177 },	// Wall-Sun-Sun
	{  2,  7958354946670647671ULL,  -443 },	// Wall-Sun-Sun
	{ -1,  7999089567018837461ULL,   670 },	// Wieferich (-1)
	{ -1,  8053710011541763981ULL,   341 },	// Wieferich (-1)
	{  2,  8507278776105749489ULL,   884 },	// Wall-Sun-Sun
	{  2,  8514937934832720943ULL,   487 },	// Wall-Sun-Sun
	{  1,  8543522855168956217ULL,  -292 },	// Wieferich (+1)
	{  1,  8658023712119711009ULL,   951 },	// Wieferich (+1)
	{  2,  8723413933276324031ULL,  -207 },	// Wall-Sun-Sun
	{ -1,  8739912239150452277ULL,  -306 },	// Wieferich (-1)
	{ -1,  8779591065424416509ULL,  -954 },	// Wieferich (-1)
	{  2,  8794741429288631437ULL,   310 },	// Wall-Sun-Sun
	{ -1,  8848807573135524451ULL,   124 },	// Wieferich (-1)
	{  2,  8861124222642636949ULL,  -607 },	// Wall-Sun-Sun
	{  2,  8868302353574310991ULL,   388 },	// Wall-Sun-Sun
	{ -1,  8879866994888308987ULL,  -656 },	// Wieferich (-1)
	{ -1,  8952835865393553173ULL,   924 },	// Wieferich (-1)
	{  2,  8979048862586759903ULL,  -691 },	// Wall-Sun-Sun
	{  2,  9097354956144326951ULL,   720 },	// Wall-Sun-Sun
	{  2,  9184446010474298527ULL,  -809 },	// Wall-Sun-Sun
	{  2,  9259070788523487979ULL,   -73 },	// Wall-Sun-Sun
	{  2,  9270279782633654821ULL,    82 },	// Wall-Sun-Sun
	{  2,  9370464912497437279ULL,   900 },	// Wall-Sun-Sun
	{  2,  9505309448978877617ULL,    33 },	// Wall-Sun-Sun
	{  1,  9529624116562984871ULL,  -542 },	// Wieferich (+1)
	{  1,  9571749746681518783ULL,   332 },	// Wieferich (+1)
	{  1,  9621008192449372457ULL,  -808 },	// Wieferich (+1)
	{  1,  9683980399655730919ULL,   123 },	// Wieferich (+1)
	{ -1,  9759765431437634077ULL,  -119 },	// Wieferich (-1)
	{  2,  9877505520555422059ULL,  -421 },	// Wall-Sun-Sun
	{  2, 10017779178182939981ULL,  -902 },	// Wall-Sun-Sun
	{ -1, 10103759669238162691ULL,  -266 },	// Wieferich (-1)
	{ -1, 10200068229570472219ULL,    21 },	// Wieferich (-1)
	{  1, 10298527459407561769ULL,  -648 },	// Wieferich (+1)
	{  2, 10718516612885132099ULL,   531 },	// Wall-Sun-Sun
	{ -1, 10845096627423147101ULL,   485 },	// Wieferich (-1)
	{  1, 10861975260229830097ULL,   856 },	// Wieferich (+1)
	{ -1, 10932528371306374979ULL,  -626 },	// Wieferich (-1)
	{ -1, 10943332563833050301ULL,   735 },	// Wieferich (-1)
	{  2, 10944629256649189877ULL,   631 },	// Wall-Sun-Sun
	{  2, 10959687488003911823ULL,   280 },	// Wall-Sun-Sun
	{ -1, 11076324449140415693ULL,   137 },	// Wieferich (-1)
	{  2, 11090693895303500441ULL,   190 },	// Wall-Sun-Sun
	{  2, 11111774922279450439ULL,   907 },	// Wall-Sun-Sun
	{  1, 11114244637390018433ULL,  -131 },	// Wieferich (+1)
	{  2, 11151310329739001173ULL,    31 },	// Wall-Sun-Sun
	{ -1, 11162483985123090779ULL,  -670 },	// Wieferich (-1)
	{  2, 11373474529885509751ULL,  -278 },	// Wall-Sun-Sun
	{  2, 11414184111479772409ULL,  -124 },	// Wall-Sun-Sun
	{  2, 11537238918881685883ULL,  -755 },	// Wall-Sun-Sun
	{ -1, 11767955188430098549ULL,  -196 },	// Wieferich (-1)
	{  2, 11829470549056385009ULL,  -821 },	// Wall-Sun-Sun
	{  2, 11839766231536748227ULL,  -780 },	// Wall-Sun-Sun
	{  2, 11854419707555727469ULL,  -214 },	// Wall-Sun-Sun
	{  2, 11862517913740309441ULL,  -961 },	// Wall-Sun-Sun
	{  2, 11968017120695892353ULL,   343 },	// Wall-Sun-Sun
	{  2, 12082710069958157681ULL,   331 },	// Wall-Sun-Sun
	{  2, 12177890503385927849ULL,   983 },	// Wall-Sun-Sun
	{  2, 12263663774903949179ULL,   212 },	// Wall-Sun-Sun
	{  2, 12742277580054195883ULL,   492 },	// Wall-Sun-Sun
	{  2, 12909620462760874907ULL,   947 },	// Wall-Sun-Sun
	{  2, 13006052552303652229ULL,   -32 },	// Wall-Sun-Sun
	{  2, 13145209112234203777ULL,  -872 },	// Wall-Sun-Sun
	{  2, 13322668136749395653ULL,  -335 },	// Wall-Sun-Sun
	{  2, 13386336593772526259ULL,  -729 },	// Wall-Sun-Sun
	{  1, 13404140440056384433ULL,  -525 },	// Wieferich (+1)
	{  2, 13447156888314323441ULL,  -151 },	// Wall-Sun-Sun
	{  1, 13813835302018784489ULL,   238 },	// Wieferich (+1)
	{  1, 14172895861631974783ULL,   261 },	// Wieferich (+1)
	{  2, 14328311794244833507ULL,  -276 },	// Wall-Sun-Sun
	{ -1, 14332914783187061917ULL,   286 },	// Wieferich (-1)
	{  2, 14373148676636027503ULL,   982 },	// Wall-Sun-Sun
	{  2, 14388133862937852841ULL,   671 },	// Wall-Sun-Sun
	{  1, 14676559088688147199ULL,   599 },	// Wieferich (+1)
	{  1, 15045954401770638937ULL,   846 },	// Wieferich (+1)
	{ -1, 15178632859911466459ULL,   293 },	// Wieferich (-1)
	{ -1, 15253013146963982251ULL,   795 },	// Wieferich (-1)
	{  1, 15299792885945823337ULL,  -342 },	// Wieferich (+1)
	{  2, 15319347756273706451ULL,   399 },	// Wall-Sun-Sun
	{  2, 15456237160962764429ULL,  -506 },	// Wall-Sun-Sun
	{ -1, 15522635731859987851ULL,  -495 },	// Wieferich (-1)
	{  1, 15533465797177805039ULL,   332 },	// Wieferich (+1)
	{ -1, 15941207252207374237ULL,  -695 },	// Wieferich (-1)
	{  2, 16042482897062093599ULL,   359 },	// Wall-Sun-Sun
	{ -1, 16105686739572006827ULL,   616 },	// Wieferich (-1)
	{  2, 16139873126966602073ULL,  -401 },	// Wall-Sun-Sun
	{ -1, 16265690558690735579ULL,   120 },	// Wieferich (-1)
	{  1, 16974770338508488609ULL,  -115 },	// Wieferich (+1)
	{ -1, 16995803787806875147ULL,   934 },	// Wieferich (-1)
	{  2, 17025065607039017551ULL,   914 },	// Wall-Sun-Sun
	{  2, 17073617879183187379ULL,   975 },	// Wall-Sun-Sun
	{ -1, 17242875892648725251ULL,   115 },	// Wieferich (-1)
	{  1, 17364013979720537383ULL,  -638 },	// Wieferich (+1)
	{ -1, 17419873302792831571ULL,  -844 },	// Wieferich (-1)
	{  2, 17673048681240039397ULL,   524 },	// Wall-Sun-Sun
	{  2, 17805544934074260911ULL,  -480 },	// Wall-Sun-Sun
	{ -1, 17878437191252024357ULL,   705 },	// Wieferich (-1)
	{  1, 17982035616522306937ULL,   166 },	// Wieferich (+1)
	{  1, 18229030946130369823ULL,  -855 },	// Wieferich (+1)
};
