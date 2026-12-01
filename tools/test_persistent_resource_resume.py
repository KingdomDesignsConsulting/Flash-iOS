import copy,unittest
from qualify_persistent_service import validate_resource_resume
from service_journal import ServiceFault
class ResumeTests(unittest.TestCase):
 def setUp(self):
  self.p={'installation':'fixture','binary_sha256':'native-fixture','native_source':'source-fixture'};self.r=dict(installation='fixture',native_binary_sha256='native-fixture',native_source='source-fixture',status='FAIL_OR_BLOCKED',cases=[],error='REAL_RESOURCE_FAILURE; operator memory-ready confirmation required',launch_reservations=[{'id':1}])
 def test_preserves_charged_reservation(self):validate_resource_resume(self.r,self.p,'FAULTED',1,True)
 def test_requires_new_memory_confirmation(self):
  with self.assertRaises(ServiceFault):validate_resource_resume(self.r,self.p,'FAULTED',1,False)
 def test_refuses_identity_count_cleanup_changes(self):
  for k,v in [('installation','other'),('native_binary_sha256','other'),('native_source','other'),('cleanup_error','unreaped')]:
   with self.subTest(k=k):
    r=copy.deepcopy(self.r);r[k]=v
    with self.assertRaises(ServiceFault):validate_resource_resume(r,self.p,'FAULTED',1,True)
  with self.assertRaises(ServiceFault):validate_resource_resume(self.r,self.p,'FAULTED',0,True)
 def test_never_repeats_previously_passed_groups(self):
  self.r['cases']=[{'case':'already-passed','status':'PASS'}]
  with self.assertRaises(ServiceFault):validate_resource_resume(self.r,self.p,'FAULTED',1,True)
if __name__=='__main__':unittest.main()
